from __future__ import annotations

from typing import Optional

import torch
import torch.nn.functional as F

from .render.camera import Cameras
from .render.strand_raster import rasterize_strands, render_head_depth


def srgb_to_linear(c):
    return torch.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def linear_to_srgb(c):
    c = c.clamp(0, 1)
    return torch.where(c <= 0.0031308, c * 12.92, 1.055 * c ** (1 / 2.4) - 0.055)


def luminance(c):
    return c @ c.new_tensor([0.2126, 0.7152, 0.0722])


def robust_color(lin: torch.Tensor, lo: float = 0.1, hi: float = 0.9) -> torch.Tensor:
    y = luminance(lin)
    a, b = torch.quantile(y, torch.tensor([lo, hi], device=y.device))
    sel = lin[(y >= a) & (y <= b)]
    return (sel if len(sel) else lin).median(0).values


def _fill_along(col: torch.Tensor, vis: torch.Tensor) -> torch.Tensor:
    N, T, _ = col.shape
    idx = torch.arange(T, device=col.device)[None].expand(N, T)
    big = T * 4
    fwd = torch.where(vis, idx, torch.full_like(idx, -big)).cummax(1).values
    bwd = torch.where(vis, idx, torch.full_like(idx, big)).flip(1).cummin(1).values.flip(1)
    near = torch.where((idx - fwd) <= (bwd - idx), fwd, bwd).clamp(0, T - 1)
    return col.gather(1, near[..., None].expand(-1, -1, 3))


@torch.no_grad()
def estimate_hair_colors(
    pts: torch.Tensor,
    img: torch.Tensor,
    cam: Cameras,
    head_surface: tuple,
    hair_mask: Optional[torch.Tensor] = None,
    erode: int = 2,
    depth_tol: float = 4.0,
    k: int = 8,
    variation: float = 0.5,
    smooth: int = 7,
    chroma_tol: float = 0.35,
    lum_tol: float = 1.0,
) -> dict:
    dev = pts.device
    N, T, _ = pts.shape
    S = cam.size
    lin = srgb_to_linear(img.to(dev).float())
    hp, hn = head_surface
    head_depth = render_head_depth(hp.to(dev), hn.to(dev), cam)[0]
    r = rasterize_strands(pts, cam, head_depth=head_depth)
    m = r["mask"].float()[None, None]
    if erode > 0:
        m = -F.max_pool2d(-m, 2 * erode + 1, 1, erode)
    m = m[0, 0] > 0.5
    if hair_mask is not None:
        m &= hair_mask.to(dev).bool()
    if int(m.sum()) < 50:
        m = r["mask"]
    if int(m.sum()) < 50:
        grey = lin.new_tensor([0.05, 0.04, 0.035])
        return dict(color=grey, colors=grey.expand(N, T, 3).clone(), visible=torch.zeros(N, device=dev))
    color = robust_color(lin[:, m].T)

    blur = F.avg_pool2d(lin[None], 3, 1, 1)[0]
    px, z = cam.project(pts.reshape(1, -1, 3))
    px, z = px[0], z[0]
    xi, yi = px[:, 0].round().long(), px[:, 1].round().long()
    inb = (xi >= 0) & (xi < S) & (yi >= 0) & (yi < S)
    xi, yi = xi.clamp(0, S - 1), yi.clamp(0, S - 1)
    vis = inb & m[yi, xi] & (z <= r["depth"][yi, xi] + depth_tol)
    grid = (px / (S - 1) * 2 - 1)[None, None]
    samp = F.grid_sample(blur[None], grid, align_corners=True)[0, :, 0].T

    y = luminance(samp)
    if bool(vis.any()):
        a, b = torch.quantile(y[vis], torch.tensor([0.1, 0.9], device=dev))
        vis &= (y >= a) & (y <= b)

    eps = 2e-3
    chroma = lambda c: ((c + eps) / (luminance(c) + eps)[..., None]).log()
    dc = (chroma(samp) - chroma(color)).abs().max(-1).values
    dy = ((y + eps) / (luminance(color) + eps)).log().abs()
    vis &= (dc < chroma_tol) & (dy < lum_tol)
    vis = vis.reshape(N, T)
    samp = samp.reshape(N, T, 3)

    seen = vis.any(1)
    col = color.expand(N, T, 3).clone()
    if bool(seen.any()):
        col[seen] = _fill_along(samp[seen], vis[seen])
        unseen = (~seen).nonzero().squeeze(1)
        if len(unseen):
            src = seen.nonzero().squeeze(1)
            roots = pts[:, 0]
            for ch in torch.split(unseen, 4096):
                d = torch.cdist(roots[ch], roots[src])
                nn = d.topk(min(k, len(src)), largest=False).indices
                col[ch] = col[src[nn]].mean(1)

    if smooth > 1:
        c = F.pad(col.permute(0, 2, 1), (smooth // 2, smooth // 2), mode="replicate")
        col = F.avg_pool1d(c, smooth, 1).permute(0, 2, 1)
    ratio = (col.clamp_min(1e-4) / color.clamp_min(1e-4)).log().clamp(-1.2, 1.2)
    col = color * (variation * ratio).exp()
    return dict(color=color, colors=col.clamp(0, 1), visible=vis.float().mean(1))
