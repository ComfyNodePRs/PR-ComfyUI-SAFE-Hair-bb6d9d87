from __future__ import annotations

from typing import Dict, Optional

import torch
import torch.nn.functional as F

from .camera import Cameras


def _splat(pix: torch.Tensor, z: torch.Tensor, attrs: Dict[str, torch.Tensor], size: int, z_eps: float = 0.5):
    HW = size * size
    zbuf = torch.full((HW,), float("inf"), device=z.device).scatter_reduce(0, pix, z, reduce="amin", include_self=True)
    win = z <= zbuf[pix] + z_eps
    out = {}
    for k, a in attrs.items():
        buf = torch.zeros(HW, a.shape[1], device=z.device, dtype=a.dtype)
        buf[pix[win]] = a[win]
        out[k] = buf.T.reshape(a.shape[1], size, size)
    out["zbuf"] = zbuf.reshape(size, size)
    return out


def render_head_depth(surface_pts: torch.Tensor, surface_nrm: torch.Tensor, cam: Cameras, radius: int = 1):
    size = cam.size
    px, z = cam.project(surface_pts[None])
    px, z = px[0], z[0]
    ok = z > 1e-3
    px, z, n = px[ok], z[ok], surface_nrm[ok]
    pixs, zs, ns = [], [], []
    for dx in range(-radius, radius + 1):
        for dy in range(-radius, radius + 1):
            x = (px[:, 0] + dx).round().long()
            y = (px[:, 1] + dy).round().long()
            inb = (x >= 0) & (x < size) & (y >= 0) & (y < size)
            pixs.append(y[inb] * size + x[inb])
            zs.append(z[inb])
            ns.append(n[inb])
    pix, z, n = torch.cat(pixs), torch.cat(zs), torch.cat(ns)
    dev = surface_pts.device
    if pix.numel() == 0:
        return torch.full((size, size), float("inf"), device=dev), torch.zeros(3, size, size, device=dev), torch.zeros(size, size, dtype=torch.bool, device=dev)
    out = _splat(pix, z, {"n": n}, size, z_eps=2.0)
    depth = out["zbuf"]
    return depth, out["n"], torch.isfinite(depth)


def rasterize_strands(
    pts: torch.Tensor,
    cam: Cameras,
    head_depth: Optional[torch.Tensor] = None,
    strand_mask: Optional[torch.Tensor] = None,
    max_samples: int = 24,
    occlusion_margin: float = 1.0,
    extra_attrs: Optional[Dict[str, torch.Tensor]] = None,
) -> Dict[str, torch.Tensor]:
    size = cam.size
    device = pts.device
    N, T, _ = pts.shape
    if strand_mask is not None:
        pts = pts[strand_mask]
        sids = torch.nonzero(strand_mask).squeeze(1)
        if extra_attrs:
            extra_attrs = {k: v[strand_mask] for k, v in extra_attrs.items()}
    else:
        sids = torch.arange(N, device=device)
    n = pts.shape[0]
    empty = dict(
        mask=torch.zeros(size, size, dtype=torch.bool, device=device),
        depth=torch.full((size, size), float("inf"), device=device),
        orient=torch.zeros(2, size, size, device=device),
        tangent=torch.zeros(3, size, size, device=device),
        u=torch.zeros(1, size, size, device=device),
        sid=torch.full((size, size), -1, dtype=torch.long, device=device),
    )
    if extra_attrs:
        for k, v in extra_attrs.items():
            empty[k] = torch.zeros(v.shape[1], size, size, device=device, dtype=v.dtype)
    if n == 0:
        return empty
    px, z = cam.project(pts.reshape(1, -1, 3))
    px, z = px[0].reshape(n, T, 2), z[0].reshape(n, T)
    p0, p1 = px[:, :-1].reshape(-1, 2), px[:, 1:].reshape(-1, 2)
    z0, z1 = z[:, :-1].reshape(-1), z[:, 1:].reshape(-1)
    seg3 = (pts[:, 1:] - pts[:, :-1]).reshape(-1, 3)
    tan3 = seg3 / (seg3.norm(dim=-1, keepdim=True) + 1e-9)
    useg = (torch.arange(T - 1, device=device, dtype=torch.float32) / max(T - 2, 1))[None].expand(n, -1).reshape(-1)
    seg_strand = torch.arange(n, device=device)[:, None].expand(n, T - 1).reshape(-1)
    lo = torch.minimum(p0, p1)
    hi = torch.maximum(p0, p1)
    keep = (z0 > 1e-3) & (z1 > 1e-3) & (hi[:, 0] >= 0) & (hi[:, 1] >= 0) & (lo[:, 0] < size) & (lo[:, 1] < size)
    if not bool(keep.any()):
        return empty
    p0, p1, z0, z1, tan3, useg, seg_strand = p0[keep], p1[keep], z0[keep], z1[keep], tan3[keep], useg[keep], seg_strand[keep]
    ext = (p1 - p0).abs().max(dim=1).values
    cnt = (ext.ceil().long() + 1).clamp(1, max_samples)
    M = int(cnt.sum())
    rep = torch.repeat_interleave(torch.arange(cnt.shape[0], device=device), cnt)
    start = torch.cumsum(cnt, 0) - cnt
    w = (torch.arange(M, device=device) - start[rep]).float() / (cnt[rep] - 1).clamp_min(1).float()
    xy = p0[rep] + (p1[rep] - p0[rep]) * w[:, None]
    zz = z0[rep] + (z1[rep] - z0[rep]) * w
    x = xy[:, 0].round().long()
    y = xy[:, 1].round().long()
    inb = (x >= 0) & (x < size) & (y >= 0) & (y < size)
    pix = (y * size + x)[inb]
    zz, rep, w = zz[inb], rep[inb], w[inb]
    if head_depth is not None:
        vis = zz <= head_depth.reshape(-1)[pix] + occlusion_margin
        pix, zz, rep, w = pix[vis], zz[vis], rep[vis], w[vis]
    if pix.numel() == 0:
        return empty
    d2 = p1 - p0
    d2 = d2 / (d2.norm(dim=-1, keepdim=True) + 1e-9)
    ang = torch.atan2(d2[:, 1], d2[:, 0])
    orient = torch.stack([torch.cos(2 * ang), torch.sin(2 * ang)], dim=1)
    attrs = {"orient": orient[rep], "tangent": tan3[rep], "sid": sids[seg_strand][rep, None].float(), "u": (useg[rep] + w / max(T - 2, 1))[:, None].clamp(0, 1)}
    if extra_attrs:
        for k, v in extra_attrs.items():
            attrs[k] = v[seg_strand[rep]]
    out = _splat(pix, zz, attrs, size)
    depth = out.pop("zbuf")
    mask = torch.isfinite(depth)
    sid = out.pop("sid")[0].long()
    sid[~mask] = -1
    out.update(mask=mask, depth=depth, sid=sid)
    return out


HAIR_PALETTE = torch.tensor(
    [[0.05, 0.04, 0.035], [0.12, 0.08, 0.05], [0.25, 0.16, 0.10], [0.40, 0.27, 0.16], [0.62, 0.47, 0.30], [0.80, 0.68, 0.48], [0.45, 0.20, 0.10], [0.70, 0.70, 0.70]]
)
SKIN_PALETTE = torch.tensor([[0.95, 0.80, 0.70], [0.87, 0.70, 0.60], [0.76, 0.57, 0.45], [0.58, 0.40, 0.30], [0.40, 0.27, 0.20]])


def sample_appearance(generator: Optional[torch.Generator] = None, aug: bool = True) -> dict:
    if not aug:
        return dict(hair=HAIR_PALETTE[2], skin=SKIN_PALETTE[1], bg0=torch.tensor([0.82, 0.84, 0.88]), bg1=torch.tensor([0.82, 0.84, 0.88]), light=torch.tensor([0.3, 0.8, 0.6]), strand_var=0.0, root_dark=0.0, spec=0.25, noise=0.0, blur=0.0)
    g = generator

    def r(*shape):
        return torch.rand(*shape, generator=g)

    hair = HAIR_PALETTE[torch.randint(len(HAIR_PALETTE), (1,), generator=g)].squeeze(0) * (0.8 + 0.4 * r(3))
    skin = SKIN_PALETTE[torch.randint(len(SKIN_PALETTE), (1,), generator=g)].squeeze(0) * (0.9 + 0.2 * r(3))
    light = torch.stack([r(1)[0] * 2 - 1, 0.2 + 0.8 * r(1)[0], 0.3 + 0.7 * r(1)[0]])
    return dict(
        hair=hair.clamp(0, 1),
        skin=skin.clamp(0, 1),
        bg0=r(3),
        bg1=r(3),
        light=light,
        strand_var=0.25 * r(1).item(),
        root_dark=0.4 * r(1).item(),
        spec=0.1 + 0.3 * r(1).item(),
        noise=0.03 * r(1).item(),
        blur=float(r(1).item() < 0.3) * r(1).item(),
    )


def render_portrait(pts: torch.Tensor, cam: Cameras, head_surface: tuple, app: Optional[dict] = None, strand_mask: Optional[torch.Tensor] = None, max_strands: Optional[int] = None, generator: Optional[torch.Generator] = None) -> Dict[str, torch.Tensor]:
    device = pts.device
    app = app or sample_appearance(aug=False)
    hp, hn = head_surface
    head_depth, head_n, head_mask = render_head_depth(hp.to(device), hn.to(device), cam)
    if max_strands is not None and pts.shape[0] > max_strands:
        sel = torch.randperm(pts.shape[0], generator=generator)[:max_strands].to(device)
        sm = torch.zeros(pts.shape[0], dtype=torch.bool, device=device)
        sm[sel] = True
        strand_mask = sm if strand_mask is None else (strand_mask & sm)
    tint = 1.0 + app["strand_var"] * (torch.rand(pts.shape[0], 1, generator=generator).to(device) * 2 - 1)
    r = rasterize_strands(pts, cam, head_depth=head_depth, strand_mask=strand_mask, extra_attrs={"tint": tint})
    l = app["light"].to(device)
    l = l / l.norm()

    tl = (r["tangent"] * l[:, None, None]).sum(0).clamp(-1, 1)
    diffuse = torch.sqrt((1 - tl * tl).clamp_min(0))
    shade = (0.3 + 0.7 * diffuse) * r["tint"][0] * (1 - app["root_dark"] * (1 - r["u"][0]).pow(3))
    hair_rgb = app["hair"].to(device)[:, None, None] * shade[None] + app["spec"] * diffuse.pow(32)[None]
    lam = (head_n * l[:, None, None]).sum(0).clamp_min(0)
    skin = app["skin"].to(device)[:, None, None] * (0.45 + 0.55 * lam)[None]
    S = cam.size
    ramp = torch.linspace(0, 1, S, device=device)[None, :, None]
    bg = app["bg0"].to(device)[:, None, None] * (1 - ramp) + app["bg1"].to(device)[:, None, None] * ramp
    bg = bg.expand(3, S, S)
    img = torch.where(head_mask[None], skin, bg)
    img = torch.where(r["mask"][None], hair_rgb, img)
    if app["blur"] > 0:
        k = 3
        img = (1 - app["blur"]) * img + app["blur"] * F.avg_pool2d(img[None], k, 1, k // 2)[0]
    if app["noise"] > 0:
        img = img + app["noise"] * torch.randn(img.shape, device=device)
    return dict(image=img.clamp(0, 1), mask=r["mask"], orient=r["orient"], depth=r["depth"], head_depth=head_depth, head_mask=head_mask, sid=r["sid"])
