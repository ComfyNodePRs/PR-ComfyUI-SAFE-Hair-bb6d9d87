from __future__ import annotations

from typing import Optional

import torch

from .camera import Cameras


def _splat_weights(px: torch.Tensor, size: int, sigma: float):
    x0 = px[:, 0].floor()
    y0 = px[:, 1].floor()
    out = []
    for dx in (0.0, 1.0):
        for dy in (0.0, 1.0):
            xi, yi = x0 + dx, y0 + dy
            w = torch.exp(-((px[:, 0] - xi) ** 2 + (px[:, 1] - yi) ** 2) / (2 * sigma * sigma))
            ok = (xi >= 0) & (xi < size) & (yi >= 0) & (yi < size)
            out.append(((yi.clamp(0, size - 1) * size + xi.clamp(0, size - 1)).long(), w, ok))
    return out


def soft_render(
    pts: torch.Tensor,
    cam: Cameras,
    opacity: Optional[torch.Tensor] = None,
    head_depth: Optional[torch.Tensor] = None,
    sigma: float = 0.7,
    density: float = 2.0,
    sub: int = 2,
    depth_tau: float = 5.0,
):
    size = cam.size
    N, T, _ = pts.shape
    a = torch.linspace(0, 1, sub + 1, device=pts.device)[:-1]
    p0, p1 = pts[:, :-1], pts[:, 1:]
    samp = p0[:, :, None] + (p1 - p0)[:, :, None] * a[None, None, :, None]
    px, z = cam.project(samp.reshape(1, -1, 3))
    px, z = px[0], z[0]
    seg_px0, seg_px1 = cam.project(p0.reshape(1, -1, 3))[0][0], cam.project(p1.reshape(1, -1, 3))[0][0]
    d2 = (seg_px1 - seg_px0).reshape(N, T - 1, 1, 2).expand(-1, -1, sub, -1).reshape(-1, 2)
    d2 = d2 / (d2.norm(dim=-1, keepdim=True) + 1e-6)
    ori = torch.stack([d2[:, 0] ** 2 - d2[:, 1] ** 2, 2 * d2[:, 0] * d2[:, 1]], dim=-1)
    op = torch.ones(N, device=pts.device) if opacity is None else opacity
    op = op[:, None].expand(N, (T - 1) * sub).reshape(-1)
    keep = z > 1e-3
    if head_depth is not None:
        xi = px[:, 0].detach().round().long().clamp(0, size - 1)
        yi = px[:, 1].detach().round().long().clamp(0, size - 1)
        keep = keep & (z.detach() <= head_depth[yi, xi] + 1.0)
    px, z, ori, op = px[keep], z[keep], ori[keep], op[keep]
    HW = size * size
    with torch.no_grad():
        zmin = torch.full((HW,), float("inf"), device=pts.device)
        xi = px[:, 0].round().long().clamp(0, size - 1)
        yi = px[:, 1].round().long().clamp(0, size - 1)
        zmin = zmin.scatter_reduce(0, yi * size + xi, z, reduce="amin")
    acc = torch.zeros(HW, device=pts.device)
    oacc = torch.zeros(HW, 2, device=pts.device)
    wacc = torch.zeros(HW, device=pts.device)
    for idx, w, ok in _splat_weights(px, size, sigma):
        w = w * ok * op
        acc = acc.index_add(0, idx, w)
        zw = torch.exp(-((z - zmin[idx]).clamp_min(0) / depth_tau).detach()).nan_to_num(0.0)
        oacc = oacc.index_add(0, idx, ori * (w * zw)[:, None])
        wacc = wacc.index_add(0, idx, w * zw)
    mask = 1 - torch.exp(-density * acc)
    orient = oacc / (wacc[:, None] + 1e-6)
    orient = orient / (orient.norm(dim=-1, keepdim=True) + 1e-6)
    return mask.reshape(size, size), orient.T.reshape(2, size, size)
