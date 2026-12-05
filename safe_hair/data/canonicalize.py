from __future__ import annotations

from typing import Dict, Optional, Sequence

import numpy as np
import torch
from scipy.spatial import cKDTree

from ..scalp.template import HeadTemplate


LENGTH_SCALE = 100.0


def pad_strands(strands: Sequence[np.ndarray]):
    lens = torch.tensor([len(s) for s in strands], dtype=torch.long)
    P = int(lens.max())
    out = torch.zeros(len(strands), P, 3)
    for i, s in enumerate(strands):
        out[i, : len(s)] = torch.as_tensor(np.asarray(s, np.float32))
        out[i, len(s) :] = out[i, len(s) - 1]
    return out, lens


def resample_by_arclength(pts: torch.Tensor, lens: torch.Tensor, T: int) -> torch.Tensor:
    N, P, _ = pts.shape
    seg = (pts[:, 1:] - pts[:, :-1]).norm(dim=-1)
    seg = seg * (torch.arange(P - 1, device=pts.device)[None] < (lens[:, None] - 1))
    cum = torch.cat([torch.zeros(N, 1, device=pts.device), seg.cumsum(1)], dim=1)
    s = torch.linspace(0, 1, T, device=pts.device)[None] * cum[:, -1:]
    idx = (torch.searchsorted(cum.contiguous(), s.contiguous(), right=True) - 1).clamp(0, P - 2)
    c0 = torch.gather(cum, 1, idx)
    c1 = torch.gather(cum, 1, idx + 1)
    w = ((s - c0) / (c1 - c0 + 1e-9)).clamp(0, 1)
    p0 = torch.gather(pts, 1, idx[..., None].expand(-1, -1, 3))
    p1 = torch.gather(pts, 1, (idx + 1)[..., None].expand(-1, -1, 3))
    return p0 + (p1 - p0) * w[..., None]


def strand_params(pts: torch.Tensor, eps: float = 1e-6):
    seg = pts[..., 1:, :] - pts[..., :-1, :]
    ln = seg.norm(dim=-1)
    L = ln.sum(-1)
    return L, ln / (L[..., None] + eps), seg / (ln[..., None] + eps)


def integrate_strand(root: torch.Tensor, L: torch.Tensor, q: torch.Tensor, d: torch.Tensor) -> torch.Tensor:
    step = (L[..., None] * q)[..., None] * d
    return torch.cat([root[..., None, :], root[..., None, :] + step.cumsum(dim=-2)], dim=-2)


def curl_descriptor(d: torch.Tensor) -> torch.Tensor:
    return torch.acos((d[..., 1:, :] * d[..., :-1, :]).sum(-1).clamp(-1, 1)).mean(-1)


def prepare_hairstyle(
    template: HeadTemplate,
    strands: Sequence[np.ndarray],
    T: int = 32,
    min_length: float = 5.0,
    max_root_dist: float = 8.0,
    root_layout: Optional[np.ndarray] = None,
    layout_tol: float = 0.5,
) -> Dict[str, object]:
    grown = [np.asarray(s, np.float32) for s in strands if len(s) >= 2]
    empty = [np.asarray(s[0], np.float32) for s in strands if len(s) == 1]
    n_in = len(grown)
    res = torch.zeros(0, T, 3)
    if grown:
        pts, lens = pad_strands(grown)
        res = resample_by_arclength(pts, lens, T)
    L, _, _ = strand_params(res)
    roots = res[:, 0]
    _, uv, dist = template.project_to_scalp(roots) if len(res) else (None, torch.zeros(0, 2), torch.zeros(0))
    on_scalp = (dist <= max_root_dist) & template.uv_in_scalp(uv)
    keep = on_scalp & (L >= min_length)
    short = on_scalp & ~keep
    empty_pts = [torch.as_tensor(np.stack(empty)) if empty else torch.zeros(0, 3), roots[short]]
    if root_layout is not None and len(root_layout):
        lay = np.asarray(root_layout, np.float32)
        if keep.any():
            d, _ = cKDTree(roots[keep].numpy()).query(lay, k=1)
            lay = lay[d > layout_tol]
        empty_pts.append(torch.as_tensor(lay))
    empty_all = torch.cat(empty_pts) if empty_pts else torch.zeros(0, 3)
    if len(empty_all):
        _, euv, edist = template.project_to_scalp(empty_all)
        empty_all = empty_all[(edist <= max_root_dist) & template.uv_in_scalp(euv)]
    stats = dict(n_in=n_in, n_valid=int(keep.sum()), n_short=int(short.sum()), n_off_scalp=int((~on_scalp).sum()), n_empty=int(len(empty_all)))
    return dict(strands=res[keep], empty=empty_all, stats=stats)


def assign_follicles(fol_pos: np.ndarray, strands: np.ndarray, empty: np.ndarray, max_dist_factor: float = 2.5):
    R = fol_pos.shape[0]
    occ = np.zeros(R, bool)
    src = np.full(R, -1, np.int64)
    N = strands.shape[0]
    if N == 0:
        return occ, src
    sites = np.concatenate([strands[:, 0], empty], 0) if len(empty) else strands[:, 0]
    tree = cKDTree(sites)
    sp, _ = tree.query(sites[:: max(1, len(sites) // 2000)], k=2)
    thr = max_dist_factor * float(np.median(sp[:, 1]))
    d, j = tree.query(fol_pos, k=1)
    occ = (j < N) & (d <= thr)
    src[occ] = j[occ]
    return occ, src




def raw_field_channels(T: int) -> int:
    return 1 + 1 + (T - 1) + (T - 1) * 3 + 1


def build_raw_field(occ: torch.Tensor, pts: torch.Tensor, cell: torch.Tensor, uv_mask: torch.Tensor, grid_res: int, frame: Optional[torch.Tensor] = None) -> torch.Tensor:
    B, R, T, _ = pts.shape
    HW = grid_res * grid_res
    L, q, d = strand_params(pts)
    if frame is not None:
        d = torch.einsum("brsj,rkj->brsk", d, frame.to(pts.device))
    occf = occ.float()
    feat = torch.cat([(L / LENGTH_SCALE)[..., None], q * (T - 1), d.reshape(B, R, -1)], dim=-1)
    Fdim = feat.shape[-1]
    idx = cell.to(pts.device)[None].expand(B, -1)
    n_all = torch.zeros(B, HW, device=pts.device).scatter_add_(1, idx, torch.ones(B, R, device=pts.device))
    n_occ = torch.zeros(B, HW, device=pts.device).scatter_add_(1, idx, occf)
    fsum = torch.zeros(B, HW, Fdim, device=pts.device).scatter_add_(1, idx[..., None].expand(-1, -1, Fdim), feat * occf[..., None])
    occ_frac = n_occ / n_all.clamp_min(1)
    fmean = fsum / n_occ.clamp_min(1)[..., None]
    mask = uv_mask.to(pts.device).float().reshape(1, HW, 1).expand(B, -1, -1)
    field = torch.cat([occ_frac[..., None], fmean, mask], dim=-1)
    return field.permute(0, 2, 1).reshape(B, -1, grid_res, grid_res)
