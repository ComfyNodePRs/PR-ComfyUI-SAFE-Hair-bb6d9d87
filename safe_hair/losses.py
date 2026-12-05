from __future__ import annotations

from typing import Dict, Optional

import torch
import torch.nn.functional as F

from .data.canonicalize import LENGTH_SCALE, curl_descriptor, strand_params
from .scalp.template import HeadTemplate


def _masked_mean(x: torch.Tensor, m: torch.Tensor) -> torch.Tensor:
    m = m.to(x.dtype)
    while m.dim() < x.dim():
        m = m[..., None]
    return (x * m).sum() / (m.expand_as(x).sum() + 1e-6)


def _sw(m: torch.Tensor, sample_w: Optional[torch.Tensor]) -> torch.Tensor:
    m = m.float()
    return m if sample_w is None else m * sample_w.view(-1, *([1] * (m.dim() - 1)))


def strand_losses(pred: Dict[str, torch.Tensor], gt_occ: torch.Tensor, gt_pts: torch.Tensor, w: dict, sample_w: Optional[torch.Tensor] = None) -> Dict[str, torch.Tensor]:
    gt_L, gt_q, gt_d = strand_params(gt_pts)
    pos_weight = ((~gt_occ).sum() / gt_occ.sum().clamp_min(1)).clamp(0.2, 5.0)
    bce = F.binary_cross_entropy_with_logits(pred["occ_logit"].float(), gt_occ.float(), pos_weight=pos_weight, reduction="none")
    l_occ = _masked_mean(bce, _sw(torch.ones_like(gt_occ), sample_w))
    occ = _sw(gt_occ, sample_w)
    l_L = _masked_mean((pred["L"] - gt_L).abs() / LENGTH_SCALE, occ)
    l_q = _masked_mean((pred["q"] - gt_q).abs().sum(-1), occ)
    cos = (pred["d"] * gt_d).sum(-1)
    l_d = _masked_mean(1.0 - cos, occ)
    l_pos = _masked_mean((pred["pts"] - gt_pts).abs().sum(-1) / LENGTH_SCALE, occ)
    total = w["occ"] * l_occ + w["L"] * l_L + w["q"] * l_q + w["d"] * l_d + w["pos"] * l_pos
    return dict(strand=total, occ=l_occ, L=l_L, q=l_q, d=l_d, pos=l_pos)


def chamfer_loss(pred_pts: torch.Tensor, gt_pts: torch.Tensor, gt_occ: torch.Tensor, n_pts: int = 4096, sample_w: Optional[torch.Tensor] = None) -> torch.Tensor:
    B = pred_pts.shape[0]
    out = []
    with torch.autocast(device_type=pred_pts.device.type, enabled=False):
        for b in range(B):
            P = pred_pts[b][gt_occ[b]].float().reshape(-1, 3)
            G = gt_pts[b][gt_occ[b]].float().reshape(-1, 3)
            if P.shape[0] == 0:
                out.append(pred_pts.sum() * 0)
                continue
            P = P[torch.randint(P.shape[0], (min(n_pts, P.shape[0]),), device=P.device)]
            G = G[torch.randint(G.shape[0], (min(n_pts, G.shape[0]),), device=G.device)]
            d2 = (P * P).sum(-1)[:, None] + (G * G).sum(-1)[None] - 2 * P @ G.T
            d = d2.clamp_min(1e-6).sqrt()
            out.append((d.min(1).values.mean() + d.min(0).values.mean()) / LENGTH_SCALE)
    loss = torch.stack(out)
    if sample_w is not None:
        return (loss * sample_w).sum() / sample_w.sum().clamp_min(1e-6)
    return loss.mean()


def validity_losses(pred: Dict[str, torch.Tensor], template: HeadTemplate, active: torch.Tensor, w: dict, normals: torch.Tensor, sample_w: Optional[torch.Tensor] = None) -> Dict[str, torch.Tensor]:
    active = _sw(active, sample_w)
    d = pred["d"]

    nd = (d[..., 0, :] * normals).sum(-1)
    l_att = _masked_mean(F.relu(w["gamma_att"] - nd), active)

    pts = pred["pts"][..., 1:, :]
    sd = template.sdf(pts.reshape(-1, 3)).reshape(pts.shape[:-1])
    l_col = _masked_mean(F.relu(w["delta_col"] - sd), active)

    bend = 1.0 - (d[..., 1:, :] * d[..., :-1, :]).sum(-1)
    l_bend = _masked_mean(bend, active)
    total = w["att"] * l_att + w["col"] * l_col + w["bend"] * l_bend
    return dict(valid=total, att=l_att, col=l_col, bend=l_bend)


def descriptor_loss(pred_desc: torch.Tensor, gt_pts: torch.Tensor, occ: torch.Tensor, sample_w: Optional[torch.Tensor] = None) -> torch.Tensor:
    gt_L, _, gt_d = strand_params(gt_pts)
    tgt = torch.stack([gt_L / LENGTH_SCALE, curl_descriptor(gt_d)], dim=-1)
    k = min(tgt.shape[-1], pred_desc.shape[-1])
    return _masked_mean((pred_desc[..., :k] - tgt[..., :k]).abs().sum(-1), _sw(occ, sample_w))


def rectified_flow_loss(v_pred: torch.Tensor, z0: torch.Tensor, z1: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
    target = z1 - z0
    err = (v_pred.float() - target.float()) ** 2
    if mask is not None:
        return _masked_mean(err, mask.expand_as(err))
    return err.mean()


def coarse_latent_loss(z_hat: torch.Tensor, z: torch.Tensor, mask: torch.Tensor, pool: int = 8) -> torch.Tensor:
    m = F.avg_pool2d(mask, pool, pool)
    a = F.avg_pool2d(z_hat.float() * mask, pool, pool) / m.clamp_min(1e-3)
    b = F.avg_pool2d(z.float() * mask, pool, pool) / m.clamp_min(1e-3)
    w = (m > 0.25).float()
    return (((a - b) ** 2) * w).sum() / (w.sum() * z.shape[1] * z.shape[0]).clamp_min(1.0)


def sample_timesteps(B: int, device, mode: str = "logit_normal", m: float = 0.0, s: float = 1.0) -> torch.Tensor:
    if mode == "uniform":
        return torch.rand(B, device=device)
    if mode == "zero":
        return torch.zeros(B, device=device)
    u = torch.randn(B, device=device) * s + m
    return torch.sigmoid(u).clamp(1e-4, 1 - 1e-4)


def silhouette_loss(pred_soft_mask: torch.Tensor, gt_mask: torch.Tensor) -> torch.Tensor:
    inter = (pred_soft_mask * gt_mask).sum()
    union = (pred_soft_mask + gt_mask - pred_soft_mask * gt_mask).sum() + 1e-6
    return 1.0 - inter / union


def orientation_loss(pred_orient: torch.Tensor, gt_orient: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    cos = (pred_orient * gt_orient).sum(0)
    return _masked_mean(1.0 - cos, mask)


def img_losses(pts: torch.Tensor, occ_prob: torch.Tensor, cams, gt_mask: torch.Tensor, gt_orient: torch.Tensor, head_depth: torch.Tensor, w: dict, density: float = 2.0, sample_w: Optional[torch.Tensor] = None) -> Dict[str, torch.Tensor]:
    from .render.diff_render import soft_render

    B = pts.shape[0]
    sw = torch.ones(B, device=pts.device) if sample_w is None else sample_w
    sil, ori = [], []
    with torch.autocast(device_type=pts.device.type, enabled=False):
        for b in range(B):
            m, o = soft_render(pts[b].float(), cams[b], occ_prob[b].float(), head_depth[b], density=density)
            gm = gt_mask[b].float()
            sil.append(silhouette_loss(m, gm))
            ori.append(orientation_loss(o, gt_orient[b].float(), (gm > 0.5) & (m.detach() > 0.1)))
    sil = (torch.stack(sil) * sw).sum() / sw.sum().clamp_min(1e-6)
    ori = (torch.stack(ori) * sw).sum() / sw.sum().clamp_min(1e-6)
    return dict(img=w["sil"] * sil + w["ori"] * ori, sil=sil, ori=ori)
