from __future__ import annotations

import glob
import os
from typing import Optional

import numpy as np
import torch
import torch.nn.functional as F

from .data.canonicalize import curl_descriptor


def _dirs(p: torch.Tensor) -> torch.Tensor:
    d = p[..., 1:, :] - p[..., :-1, :]
    return d / d.norm(dim=-1, keepdim=True).clamp_min(1e-6)


def strand_curl(p: torch.Tensor) -> torch.Tensor:
    return curl_descriptor(_dirs(p))


def smooth_strands(p: torch.Tensor, sigma: float = 2.5) -> torch.Tensor:
    r = int(3 * sigma)
    k = torch.exp(-0.5 * (torch.arange(-r, r + 1, device=p.device, dtype=p.dtype) / sigma) ** 2)
    k = (k / k.sum()).view(1, 1, -1)
    head = 2 * p[:, :1] - p[:, 1:r + 1].flip(1)
    tail = 2 * p[:, -1:] - p[:, -r - 1:-1].flip(1)
    x = torch.cat([head, p, tail], 1)
    N, L, _ = x.shape
    y = F.conv1d(x.permute(0, 2, 1).reshape(N * 3, 1, L), k).reshape(N, 3, -1).permute(0, 2, 1)
    return y


def transport_frames(c: torch.Tensor):
    t = torch.cat([c[:, 1:] - c[:, :-1], c[:, -1:] - c[:, -2:-1]], 1)
    t = t / t.norm(dim=-1, keepdim=True).clamp_min(1e-6)
    ref = torch.tensor([0.0, 0.0, 1.0], device=c.device, dtype=c.dtype).expand_as(t[:, 0])
    alt = torch.tensor([1.0, 0.0, 0.0], device=c.device, dtype=c.dtype).expand_as(t[:, 0])
    ref = torch.where((t[:, 0] * ref).sum(-1, keepdim=True).abs() > 0.9, alt, ref)
    n = torch.cross(t[:, 0], ref, dim=-1)
    n = n / n.norm(dim=-1, keepdim=True).clamp_min(1e-6)
    ns = [n]
    for i in range(1, c.shape[1]):
        n = n - (n * t[:, i]).sum(-1, keepdim=True) * t[:, i]
        n = n / n.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        ns.append(n)
    n = torch.stack(ns, 1)
    return t, n, torch.cross(t, n, dim=-1)


def residual_coords(p: torch.Tensor, sigma: float = 2.5) -> torch.Tensor:
    c = smooth_strands(p, sigma)
    _, n, b = transport_frames(c)
    r = p - c
    return torch.stack([(r * n).sum(-1), (r * b).sum(-1)], -1)


class CurlBank:
    def __init__(self, length: np.ndarray, curl: np.ndarray, res: np.ndarray, sigma: float = 2.5):
        self.length = torch.as_tensor(length, dtype=torch.float32)
        self.curl = torch.as_tensor(curl, dtype=torch.float32)
        self.res = torch.as_tensor(res, dtype=torch.float32)
        self.sigma = sigma

    @classmethod
    def build(cls, root: str, split: str = "train", n_assets: int = 3000, per_asset: int = 64, sigma: float = 2.5, seed: int = 0, min_length: float = 60.0):
        rng = np.random.default_rng(seed)
        files = sorted(glob.glob(os.path.join(root, split, "**", "*.npz"), recursive=True))
        files = [files[i] for i in rng.choice(len(files), min(n_assets, len(files)), replace=False)]
        L, C, R = [], [], []
        for f in files:
            s = np.load(f, allow_pickle=True)["strands"].astype(np.float32)
            s = s[rng.choice(len(s), min(per_asset, len(s)), replace=False)]
            p = torch.as_tensor(s)
            length = (p[:, 1:] - p[:, :-1]).norm(dim=-1).sum(-1)
            keep = length > min_length
            p = p[keep]
            if len(p) == 0:
                continue
            L.append(length[keep])
            C.append(strand_curl(p))
            R.append(residual_coords(p, sigma))
        return cls(torch.cat(L).numpy(), torch.cat(C).numpy(), torch.cat(R).numpy().astype(np.float16), sigma)

    def save(self, path: str):
        np.savez_compressed(path, length=self.length.numpy(), curl=self.curl.numpy(), res=self.res.numpy().astype(np.float16), sigma=self.sigma)

    @classmethod
    def load(cls, path: str):
        d = np.load(path)
        return cls(d["length"], d["curl"], d["res"].astype(np.float32), float(d["sigma"]))

    def to(self, device):
        self.length, self.curl, self.res = self.length.to(device), self.curl.to(device), self.res.to(device)
        return self


def strand_clumps(pts: torch.Tensor, clump_size: int = 48, iters: int = 8, generator: Optional[torch.Generator] = None):
    N, T, _ = pts.shape
    f = torch.cat([pts[:, 0], pts[:, T // 2], pts[:, -1]], -1)
    K = max(1, N // clump_size)
    g = generator or torch.Generator(device=pts.device).manual_seed(0)
    c = f[torch.randperm(N, generator=g, device=pts.device)[:K]].clone()
    for _ in range(iters):
        a = torch.cdist(f, c).argmin(1)
        cnt = torch.bincount(a, minlength=K).clamp_min(1)[:, None].float()
        new = torch.zeros_like(c).index_add_(0, a, f) / cnt
        c = torch.where(torch.bincount(a, minlength=K)[:, None] > 0, new, c)
    a = torch.cdist(f, c).argmin(1)
    _, a = torch.unique(a, return_inverse=True)
    K = int(a.max()) + 1
    c = torch.zeros(K, f.shape[1], device=f.device).index_add_(0, a, f) / torch.bincount(a, minlength=K).clamp_min(1)[:, None].float()
    d = (f - c[a]).norm(dim=-1)
    medoid = torch.full((K,), -1, dtype=torch.long, device=f.device)
    best = torch.full((K,), float("inf"), device=f.device).scatter_reduce(0, a, d, "amin")
    hit = (d <= best[a]).nonzero()[:, 0]
    medoid[a[hit]] = hit
    return a, medoid


@torch.no_grad()
def add_curls(
    pts: torch.Tensor,
    target_curl: torch.Tensor,
    bank: CurlBank,
    clump_size: int = 48,
    k_nn: int = 16,
    gain: float = 1.0,
    max_scale: float = 2.0,
    root_fade: float = 0.2,
    jitter: float = 0.08,
    head=None,
    generator: Optional[torch.Generator] = None,
) -> torch.Tensor:
    dev = pts.device
    bank.to(dev)
    N, T, _ = pts.shape
    g = generator or torch.Generator(device=dev).manual_seed(0)
    length = (pts[:, 1:] - pts[:, :-1]).norm(dim=-1).sum(-1)
    target = target_curl.float() * gain
    clump, medoid = strand_clumps(pts, clump_size, generator=g)
    n_cl = medoid.shape[0]
    cnt = torch.bincount(clump, minlength=n_cl).clamp_min(1).float()
    cl_cur = torch.zeros(n_cl, device=dev).index_add_(0, clump, target) / cnt

    q = torch.stack([cl_cur / 0.05, torch.log(length[medoid].clamp_min(1)) / 0.15], -1)
    kb = torch.stack([bank.curl / 0.05, torch.log(bank.length.clamp_min(1)) / 0.15], -1)
    choice = torch.empty(n_cl, dtype=torch.long, device=dev)
    for i0 in range(0, n_cl, 4096):
        d = torch.cdist(q[i0:i0 + 4096], kb)
        nn = d.topk(min(k_nn, kb.shape[0]), largest=False).indices
        pick = torch.randint(0, nn.shape[1], (nn.shape[0],), generator=g, device=dev)
        choice[i0:i0 + 4096] = nn.gather(1, pick[:, None])[:, 0]
    res = bank.res[choice]
    ang = torch.rand(n_cl, generator=g, device=dev) * 2 * np.pi
    cs, sn = torch.cos(ang)[:, None], torch.sin(ang)[:, None]
    res = torch.stack([cs * res[..., 0] - sn * res[..., 1], sn * res[..., 0] + cs * res[..., 1]], -1)
    _, n, b = transport_frames(smooth_strands(pts[medoid], bank.sigma))
    field = res[..., :1] * n + res[..., 1:] * b
    t = _dirs(smooth_strands(pts, bank.sigma))
    t = torch.cat([t, t[:, -1:]], 1)
    disp = field[clump]
    disp = disp - (disp * t).sum(-1, keepdim=True) * t
    s = torch.arange(T, device=dev, dtype=pts.dtype) / (T - 1)
    x = (s / max(root_fade, 1e-6)).clamp(0, 1)
    disp = disp * (x * x * (3 - 2 * x))[None, :, None]

    scales = torch.linspace(0, max_scale, 17, device=dev)
    err = torch.stack([torch.zeros(n_cl, device=dev).index_add_(0, clump, (strand_curl(pts + sc * disp) - target).abs()) for sc in scales])
    best = scales[err.argmin(0)]
    sc = best[clump] * (1 + jitter * torch.randn(N, generator=g, device=dev))
    out = pts + sc[:, None, None] * disp
    if head is not None:
        q = out[:, 1:].reshape(-1, 3)
        d = head.sdf(q)
        bad = d < 0
        if bad.any():
            q[bad] = q[bad] - (d[bad] - 0.2)[:, None] * head.sdf_grad(q[bad])
        out[:, 1:] = q.view(N, T - 1, 3)
    return out
