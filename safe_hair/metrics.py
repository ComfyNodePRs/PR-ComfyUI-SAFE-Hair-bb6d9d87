from __future__ import annotations

import math
from typing import Dict, Optional, Tuple

import torch

from .render.camera import Cameras, make_cameras
from .render.strand_raster import rasterize_strands, render_head_depth
from .scalp.template import HeadTemplate


def strand_samples(pts: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    fwd = pts[:, 1:] - pts[:, :-1]
    tan = torch.cat([fwd[:, :1], 0.5 * (fwd[:, 1:] + fwd[:, :-1]), fwd[:, -1:]], dim=1)
    tan = tan / (tan.norm(dim=-1, keepdim=True) + 1e-9)
    return pts.reshape(-1, 3), tan.reshape(-1, 3)


def _nn(a: torch.Tensor, b: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    from scipy.spatial import cKDTree

    dev = a.device
    d, j = cKDTree(b.detach().float().cpu().numpy()).query(a.detach().float().cpu().numpy(), k=1, workers=-1)
    return torch.as_tensor(d, dtype=torch.float32, device=dev), torch.as_tensor(j, dtype=torch.long, device=dev)


def _subsample(x: torch.Tensor, n: int, gen: Optional[torch.Generator] = None):
    if x.shape[0] <= n:
        return torch.arange(x.shape[0], device=x.device)
    return torch.linspace(0, x.shape[0] - 1, n, device=x.device).round().long()




def _fscore_from_nn(d_pg, j, dP, dG_full, d_gp, i, dG, dP_full, tau_d, tau_deg):
    cos_t = math.cos(math.radians(tau_deg))
    ok_p = (d_pg < tau_d) & ((dP * dG_full[j]).sum(-1).abs() > cos_t)
    ok_g = (d_gp < tau_d) & ((dG * dP_full[i]).sum(-1).abs() > cos_t)
    prec = ok_p.float().mean()
    rec = ok_g.float().mean()
    f = 2 * prec * rec / (prec + rec + 1e-8)
    return dict(f=f * 100, precision=prec * 100, recall=rec * 100)




def penetration_ratio(P: torch.Tensor, template: HeadTemplate, tol: float = 0.1, chunk: int = 200_000) -> torch.Tensor:
    inside = []
    for i in range(0, P.shape[0], chunk):
        inside.append(template.sdf(P[i : i + chunk]) < -tol)
    return torch.cat(inside).float().mean() * 100


def visibility_labels(gt_pts: torch.Tensor, cam: Cameras, head_depth: torch.Tensor, eps: float = 2.0) -> torch.Tensor:
    r = rasterize_strands(gt_pts, cam, head_depth=head_depth)
    px, z = cam.project(gt_pts.reshape(1, -1, 3))
    px, z = px[0], z[0]
    size = cam.size
    x = px[:, 0].round().long().clamp(0, size - 1)
    y = px[:, 1].round().long().clamp(0, size - 1)
    zb = r["depth"][y, x]
    hd = head_depth[y, x]
    inb = (px[:, 0] >= 0) & (px[:, 0] < size) & (px[:, 1] >= 0) & (px[:, 1] < size)
    return inb & (z <= zb + eps) & (z <= hd + eps)


def silhouette_iou(pred_pts: torch.Tensor, gt_pts: torch.Tensor, template: HeadTemplate, cams: Optional[Cameras] = None, size: int = 512) -> torch.Tensor:
    dev = pred_pts.device
    cams = cams or make_cameras([0.0, 90.0, 180.0, -90.0], [0.0] * 4, 15.0, 0.5, size=size, device=dev)
    hp, hn = template.surface_samples()
    hp, hn = hp.to(dev), hn.to(dev)
    ious = []
    for i in range(len(cams)):
        c = cams[i]
        hd, _, _ = render_head_depth(hp, hn, c)
        mp = rasterize_strands(pred_pts, c, head_depth=hd)["mask"]
        mg = rasterize_strands(gt_pts, c, head_depth=hd)["mask"]
        inter = (mp & mg).sum().float()
        union = (mp | mg).sum().float()
        ious.append(inter / union.clamp_min(1))
    return torch.stack(ious).mean()


def root_metrics(pred_pts: torch.Tensor, template: HeadTemplate, tau_root: float = 2.0) -> Dict[str, torch.Tensor]:
    roots = pred_pts[:, 0]
    _, uv, dist = template.project_to_scalp(roots)
    in_mask = template.uv_in_scalp(uv)
    valid = in_mask & (dist < tau_root)
    return dict(root_dist=dist.mean(), valid_root=valid.float().mean() * 100)


def occupancy_iou(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return (a & b).sum().float() / (a | b).sum().float().clamp_min(1)




@torch.no_grad()
def evaluate_asset(
    pred_pts: torch.Tensor,
    gt_pts: torch.Tensor,
    template: HeadTemplate,
    input_cam: Cameras,
    size: int = 512,
    pred_occ: Optional[torch.Tensor] = None,
    gt_occ: Optional[torch.Tensor] = None,
    seed: int = 0,
    max_pts: int = 300_000,
    tau_d: float = 4.0,
    tau_deg: float = 40.0,
) -> Dict[str, float]:
    dev = pred_pts.device
    P, dP = strand_samples(pred_pts)
    G, dG = strand_samples(gt_pts)
    ip, ig = _subsample(P, max_pts), _subsample(G, max_pts)
    P, dP, G, dG = P[ip], dP[ip], G[ig], dG[ig]
    out = {}

    d_pg, j = _nn(P, G)
    d_gp, i = _nn(G, P)
    out["chamfer"] = (d_pg.mean() + d_gp.mean()).item()
    out["fscore"] = _fscore_from_nn(d_pg, j, dP, dG, d_gp, i, dG, dP, tau_d, tau_deg)["f"].item()

    hp, hn = template.surface_samples()
    hd, _, _ = render_head_depth(hp.to(dev), hn.to(dev), input_cam)
    vis = visibility_labels(gt_pts, input_cam, hd)[ig]
    inv = ~vis
    if inv.any():
        d_pgi, ji = _nn(P, G[inv])
        out["fscore_invisible"] = _fscore_from_nn(d_pgi, ji, dP, dG[inv], d_gp[inv], i[inv], dG[inv], dP, tau_d, tau_deg)["f"].item()
    else:
        out["fscore_invisible"] = 0.0
    out["invisible_frac"] = inv.float().mean().item()
    out["iou"] = silhouette_iou(pred_pts, gt_pts, template, size=size).item()
    out["penetration"] = penetration_ratio(P, template).item()
    rm = root_metrics(pred_pts, template)
    out["root_dist"] = rm["root_dist"].item()
    out["valid_root"] = rm["valid_root"].item()
    if pred_occ is not None and gt_occ is not None:
        out["occ_iou"] = occupancy_iou(pred_occ, gt_occ).item()
    return out
