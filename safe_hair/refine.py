from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import cv2
import numpy as np
import torch
import torch.nn.functional as F
import trimesh

from .render.camera import Cameras


def resample(strands, T: int) -> np.ndarray:
    out = []
    for s in strands:
        s = np.asarray(s, np.float32)
        seg = np.linalg.norm(np.diff(s, axis=0), axis=1)
        c = np.concatenate([[0.0], np.cumsum(seg)])
        if c[-1] < 1e-6:
            out.append(np.repeat(s[:1], T, 0))
            continue
        u = np.linspace(0.0, c[-1], T)
        out.append(np.stack([np.interp(u, c, s[:, k]) for k in range(3)], 1))
    return np.stack(out).astype(np.float32) if out else np.zeros((0, T, 3), np.float32)


def smin(a, b, k):
    h = (0.5 + 0.5 * (b - a) / k).clamp(0, 1)
    return b * (1 - h) + a * h - k * h * (1 - h)


class Torso:
    def __init__(self, neck=(0.0, -18.0, 58.0, -290.0, -95.0), shoulders=(0.0, -305.0, -15.0, 190.0, 80.0, 105.0),
                 chest=(0.0, -15.0, 175.0, 105.0, -700.0, -305.0), k=30.0):
        self.neck, self.shoulders, self.chest, self.k = neck, shoulders, chest, k

    @staticmethod
    def _cylinder(x, cx, cz, rx, rz, y0, y1):
        q = torch.stack([(x[..., 0] - cx) / rx, (x[..., 2] - cz) / rz], -1)
        d_r = (q.norm(dim=-1) - 1) * min(rx, rz)
        d_y = torch.maximum(y0 - x[..., 1], x[..., 1] - y1)
        d = torch.stack([d_r, d_y], -1)
        return d.clamp_min(0).norm(dim=-1) + d.max(-1).values.clamp_max(0)

    @staticmethod
    def _ellipsoid(x, c, r):
        r = torch.tensor(r, dtype=x.dtype, device=x.device)
        p = x - torch.tensor(c, dtype=x.dtype, device=x.device)
        k0 = (p / r).norm(dim=-1)
        k1 = (p / (r * r)).norm(dim=-1)
        return k0 * (k0 - 1) / k1.clamp_min(1e-9)

    def sdf(self, x: torch.Tensor) -> torch.Tensor:
        nx, nz, nr, ny0, ny1 = self.neck
        sx, sy, sz, rx, ry, rz = self.shoulders
        cx, cz, crx, crz, cy0, cy1 = self.chest
        a = self._cylinder(x, nx, nz, nr, nr, ny0, ny1)
        b = self._ellipsoid(x, (sx, sy, sz), (rx, ry, rz))
        c = self._cylinder(x, cx, cz, crx, crz, cy0, cy1)
        return smin(smin(a, b, self.k), c, self.k)

    def grad(self, x: torch.Tensor, eps: float = 0.5) -> torch.Tensor:
        g = []
        for i in range(3):
            e = torch.zeros(3, device=x.device, dtype=x.dtype)
            e[i] = eps
            g.append(self.sdf(x + e) - self.sdf(x - e))
        g = torch.stack(g, -1)
        return g / (g.norm(dim=-1, keepdim=True) + 1e-9)

    def mesh(self) -> trimesh.Trimesh:
        nx, nz, nr, ny0, ny1 = self.neck
        sx, sy, sz, rx, ry, rz = self.shoulders
        cx, cz, crx, crz, cy0, cy1 = self.chest
        up = trimesh.transformations.rotation_matrix(-np.pi / 2, [1, 0, 0])
        neck = trimesh.creation.cylinder(radius=nr, height=ny1 - ny0, sections=64, transform=up)
        neck.apply_translation([nx, 0.5 * (ny0 + ny1), nz])
        sh = trimesh.creation.icosphere(subdivisions=4)
        sh.apply_scale([rx, ry, rz])
        sh.apply_translation([sx, sy, sz])
        ch = trimesh.creation.cylinder(radius=1.0, height=cy1 - cy0, sections=64, transform=up)
        ch.apply_scale([crx, 1.0, crz])
        ch.apply_translation([cx, 0.5 * (cy0 + cy1), cz])
        return trimesh.util.concatenate([neck, sh, ch])


class Deform(torch.nn.Module):
    lo = torch.tensor([-230.0, -700.0, -270.0])
    hi = torch.tensor([230.0, 260.0, 270.0])

    def __init__(self, g=(14, 24, 14), gl=(8, 10, 8)):
        super().__init__()
        self.D = torch.nn.Parameter(torch.zeros(1, 3, g[2], g[1], g[0]))
        self.lam = torch.nn.Parameter(torch.zeros(1, 1, gl[2], gl[1], gl[0]))

    def sample(self, field, x):
        g = ((x - self.lo.to(x.device)) / (self.hi - self.lo).to(x.device) * 2 - 1).reshape(1, -1, 1, 1, 3)
        v = F.grid_sample(field, g, mode="bilinear", padding_mode="border", align_corners=True)
        return v.reshape(field.shape[1], -1).T.reshape(*x.shape[:-1], field.shape[1])

    def length_factor(self, roots):
        return torch.exp(self.sample(self.lam, roots)[..., 0].clamp(-1.6, 0.12))

    def forward(self, P, ramp=30.0):
        N, T, _ = P.shape
        seg = (P[:, 1:] - P[:, :-1]).norm(dim=-1)
        L = seg.sum(1)
        lam = self.length_factor(P[:, 0])
        u = torch.linspace(0, 1, T, device=P.device)[None] * (lam * L)[:, None]
        cum = torch.cat([torch.zeros(N, 1, device=P.device), seg.cumsum(1)], 1)
        idx = torch.searchsorted(cum.detach().contiguous(), u.detach().contiguous()).clamp(1, T - 1) - 1
        c0 = cum.gather(1, idx)
        sl = seg.gather(1, idx).clamp_min(1e-6)
        a = ((u - c0) / sl)[..., None]
        p0 = P.gather(1, idx[..., None].expand(-1, -1, 3))
        p1 = P.gather(1, (idx + 1)[..., None].expand(-1, -1, 3))
        Q = p0 + (p1 - p0) * a
        w = (u / ramp).clamp(0, 1)
        w = (w * w * (3 - 2 * w))[..., None]
        return Q + w * self.sample(self.D, Q)

    def smoothness(self):
        def tv(m):
            return ((m[..., 1:] - m[..., :-1]) ** 2).mean() + ((m[..., 1:, :] - m[..., :-1, :]) ** 2).mean() + ((m[:, :, 1:] - m[:, :, :-1]) ** 2).mean()
        return tv(self.D), tv(self.lam)


def raycast_depth(mesh: trimesh.Trimesh, cam: Cameras, size: int) -> np.ndarray:
    R, t, K = (cam.R[0].cpu().numpy().astype(np.float64), cam.t[0].cpu().numpy().astype(np.float64), cam.K[0].cpu().numpy().astype(np.float64))
    pos = -R.T @ t
    ys, xs = np.mgrid[0:size, 0:size]
    d = np.stack([(xs + 0.5 - K[0, 2]) / K[0, 0], (ys + 0.5 - K[1, 2]) / K[1, 1], np.ones(xs.shape)], -1).reshape(-1, 3) @ R
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    loc, ri, _ = mesh.ray.intersects_location(np.repeat(pos[None], d.shape[0], 0), d, multiple_hits=False)
    dep = np.full(size * size, np.inf, np.float32)
    dep[ri] = ((loc - pos) @ R.T)[:, 2]
    return dep.reshape(size, size)


@dataclass
class Cues:
    hair: np.ndarray
    face: np.ndarray
    body: np.ndarray
    theta: np.ndarray
    conf: np.ndarray


class Target:
    def __init__(self, cues: Cues, cam: Cameras, head_scale, bust: trimesh.Trimesh, res: int = 256, device="cuda"):
        self.res, self.dev = res, torch.device(device)

        def r(m, t=0.5):
            return cv2.resize(m.astype(np.float32), (res, res), interpolation=cv2.INTER_AREA) > t

        hair, face, body = r(cues.hair), r(cues.face), r(cues.body, 0.3)
        body = body & ~hair
        self.hair = torch.from_numpy(hair).to(self.dev)
        dt = cv2.distanceTransform((~hair).astype(np.uint8), cv2.DIST_L2, 5)
        cost = dt.copy()
        cost[body & ~face] = 0
        cost[face] *= 3.0
        self.cost = torch.from_numpy(cost).float().to(self.dev)[None, None]
        th = cv2.resize(cues.theta, (res, res), interpolation=cv2.INTER_NEAREST)
        cf = cv2.resize(cues.conf, (res, res), interpolation=cv2.INTER_AREA)
        cf = np.clip(cf / (np.percentile(cf[hair], 90) + 1e-6), 0, 1) * hair if hair.any() else cf * 0
        self.ori = torch.from_numpy(np.stack([np.cos(2 * th) * cf, np.sin(2 * th) * cf, cf])).float().to(self.dev)[None]
        ys, xs = np.nonzero(hair)
        self.hair_px = torch.from_numpy(np.stack([xs, ys], 1) + 0.5).float().to(self.dev)
        K = cam.K.clone()
        K[:, :2] *= res / cam.size
        self.cam = Cameras(cam.R, cam.t, K, res).to(self.dev)
        self.hs = torch.as_tensor(head_scale, dtype=torch.float32, device=self.dev)
        scaled = trimesh.Trimesh(bust.vertices * self.hs.cpu().numpy(), bust.faces, process=False)
        self.hdep = torch.from_numpy(raycast_depth(scaled, self.cam, res)).to(self.dev)
        self.face = torch.from_numpy(face).to(self.dev)
        self.body = torch.from_numpy(body).to(self.dev)

    def project(self, X):
        sh = X.shape[:-1]
        px, z = self.cam.project(X.reshape(1, -1, 3))
        return px[0].reshape(*sh, 2), z[0].reshape(sh)

    def sample(self, img, px):
        g = (px / self.res * 2 - 1).reshape(1, -1, 1, 2)
        return F.grid_sample(img, g, mode="bilinear", padding_mode="border", align_corners=False)[0, :, :, 0].T


def image_terms(Q, tg: Target, n_cover=3000):
    px, z = tg.project(Q * tg.hs)
    res = tg.res
    xi = px[..., 0].detach().floor().long().clamp(0, res - 1)
    yi = px[..., 1].detach().floor().long().clamp(0, res - 1)
    inside = (px[..., 0] >= 0) & (px[..., 0] < res) & (px[..., 1] >= 0) & (px[..., 1] < res)
    vis = (z.detach() <= tg.hdep[yi, xi] + 1.0) & (z > 1)
    vis[:, 0] = False
    with torch.no_grad():
        lin = (yi * res + xi)[vis & inside]
        zb = torch.full((res * res,), float("inf"), device=Q.device).scatter_reduce(0, lin, z[vis & inside], reduce="amin")
        front = vis & inside & (z <= zb[yi * res + xi] + 12.0)
    l_out = tg.sample(tg.cost, px[vis])[:, 0].mean() if vis.any() else Q.sum() * 0
    pf = px[front]
    if pf.shape[0] == 0 or tg.hair_px.shape[0] == 0:
        zero = Q.sum() * 0
        return dict(out=l_out, cov=zero, ori=zero)
    if pf.shape[0] > 60000:
        pf = pf[torch.randint(pf.shape[0], (60000,), device=Q.device)]
    tpx = tg.hair_px[torch.randint(tg.hair_px.shape[0], (n_cover,), device=Q.device)]
    d = torch.cdist(tpx, pf).min(1).values
    l_cov = F.huber_loss(d, torch.zeros_like(d), delta=2.0)
    seg = px[:, 1:] - px[:, :-1]
    seg = torch.cat([seg, seg[:, -1:]], 1)
    t2 = seg / (seg.norm(dim=-1, keepdim=True) + 1e-6)
    o2 = torch.stack([t2[..., 0] ** 2 - t2[..., 1] ** 2, 2 * t2[..., 0] * t2[..., 1]], -1)
    to = tg.sample(tg.ori, px[front])
    l_ori = (to[:, 2] - (o2[front] * to[:, :2]).sum(-1)).mean()
    return dict(out=l_out, cov=l_cov, ori=l_ori)


@torch.no_grad()
def silhouette_iou(Q, tg: Target):
    res = tg.res
    X = Q * tg.hs
    X = torch.cat([X, 0.5 * (X[:, 1:] + X[:, :-1])], 1)
    px, z = tg.project(X)
    xi, yi = px[..., 0].round().long(), px[..., 1].round().long()
    ok = (xi >= 0) & (xi < res) & (yi >= 0) & (yi < res)
    xi, yi, z = xi[ok], yi[ok], z[ok]
    vis = z <= tg.hdep[yi, xi] + 1.0
    m = torch.zeros(res, res, dtype=torch.bool, device=Q.device)
    m[yi[vis], xi[vis]] = True
    m = F.max_pool2d(m.float()[None, None], 3, 1, 1)[0, 0] > 0
    T = tg.hair
    inter = (m & T).sum().float()
    fp = (m & ~T & ~tg.body).sum().float()
    fn = (T & ~m).sum().float()
    return float(inter / (inter + fp + fn).clamp_min(1)), m


@torch.no_grad()
def hair_extent(tg: Target, z_plane=60.0):
    rows = torch.nonzero(tg.hair.any(1)).squeeze(1)
    if len(rows) == 0:
        return None, False
    ys = torch.linspace(-900, 300, 1201, device=tg.dev)
    X = torch.stack([torch.zeros_like(ys), ys, torch.full_like(ys, z_plane)], -1) * tg.hs
    v = tg.project(X)[0][:, 1]
    row = float(rows.max()) + 1.0
    i = int(torch.searchsorted(-v.contiguous(), torch.tensor([-row], device=tg.dev)).clamp(0, len(ys) - 1))
    return float(ys[i]), int(rows.max()) >= tg.res - 3


def length_rule(tg: Target, chin_y: float, short_margin=20.0, floor_margin=50.0, grow_margin=30.0):
    y, leaves = hair_extent(tg)
    if y is None:
        return None, None
    if not leaves and y > chin_y - short_margin:
        return y - floor_margin, None
    return None, y - (grow_margin if leaves else 0.0)


def trim(strands, floor: Optional[float], below_root=20.0, jitter=35.0, seed=0):
    strands = [np.asarray(s, np.float32) for s in strands]
    if floor is None:
        return strands
    rng = np.random.default_rng(seed)
    out = []
    for s in strands:
        lim = min(floor + rng.uniform(0, jitter), s[0, 1] - below_root)
        bad = np.nonzero(s[:, 1] < lim)[0]
        if len(bad) == 0 or bad[0] == 0:
            out.append(s)
            continue
        i = int(bad[0])
        a, b = s[i - 1], s[i]
        f = (a[1] - lim) / max(a[1] - b[1], 1e-6)
        out.append(np.concatenate([s[:i], (a + f * (b - a))[None]]))
    return out


@torch.no_grad()
def grow(P: torch.Tensor, grow_to: float, head, torso: Torso, root_z_max=10.0, step=4.0, max_len=300.0, jitter=30.0, bend=0.15, seed=0):
    gen = torch.Generator(device=P.device).manual_seed(seed)
    tip = P[:, -1]
    tan = P[:, -1] - P[:, -3]
    tan = tan / (tan.norm(dim=-1, keepdim=True) + 1e-9)
    lim = grow_to - torch.rand(P.shape[0], generator=gen, device=P.device) * jitter
    sel = (P[:, 0, 2] < root_z_max) & (tip[:, 1] > lim) & (tan[:, 1] < -0.3)
    out = [p for p in P.cpu().numpy()]
    if not sel.any():
        return out
    ids = torch.nonzero(sel).squeeze(1)
    x, d, lim = tip[ids], tan[ids], lim[ids]
    g = torch.tensor([0.0, -1.0, 0.0], device=P.device)
    alive = torch.ones(len(ids), dtype=torch.bool, device=P.device)
    pts, keep = [], []
    for _ in range(int(max_len / step)):
        d = d * (1 - bend) + g * bend
        d = d / (d.norm(dim=-1, keepdim=True) + 1e-9)
        xn = x + step * d
        for _ in range(2):
            s = head.sdf(xn)
            xn = xn + F.relu(2.0 - s)[:, None] * head.sdf_grad(xn)
            s = torso.sdf(xn)
            xn = xn + F.relu(3.0 - s)[:, None] * torso.grad(xn)
        d = xn - x
        d = d / (d.norm(dim=-1, keepdim=True) + 1e-9)
        x = torch.where(alive[:, None], xn, x)
        pts.append(x.clone())
        keep.append(alive.clone())
        alive = alive & (x[:, 1] > lim)
        if not alive.any():
            break
    pts = torch.stack(pts, 1).cpu().numpy()
    keep = torch.stack(keep, 1).cpu().numpy()
    for j, i in enumerate(ids.tolist()):
        out[i] = np.concatenate([out[i], pts[j][keep[j]]])
    return out


DEFAULT_WEIGHTS = dict(out=1.0, cov=1.0, ori=2.0, smooth=0.05, lsmooth=0.5, mag=1e-5, col=5.0, seg=0.5)


def fit(P: np.ndarray, tg: Target, head, torso: Torso, iters=500, n_batch=4000, w=None, log=None, seed=0):
    w = dict(DEFAULT_WEIGHTS, **(w or {}))
    dev = tg.dev
    torch.manual_seed(seed)
    model = Deform().to(dev)
    opt = torch.optim.Adam([dict(params=[model.D], lr=0.5), dict(params=[model.lam], lr=0.01)])
    Pt = torch.from_numpy(P).to(dev)
    seg0 = (Pt[:, 1:] - Pt[:, :-1]).norm(dim=-1).mean(1)
    for it in range(iters):
        idx = torch.randint(Pt.shape[0], (min(n_batch, Pt.shape[0]),), device=dev)
        Q = model(Pt[idx])
        li = image_terms(Q, tg)
        ls, lls = model.smoothness()
        qq = Q[:, 2:].reshape(-1, 3)
        l_col = F.relu(2.0 - head.sdf(qq)).pow(2).mean() + F.relu(3.0 - torso.sdf(qq)).pow(2).mean()
        segq = (Q[:, 1:] - Q[:, :-1]).norm(dim=-1)
        l_seg = ((segq / (seg0[idx, None] * model.length_factor(Pt[idx, 0])[:, None] + 1e-6) - 1) ** 2).mean()
        loss = (w["out"] * li["out"] + w["cov"] * li["cov"] + w["ori"] * li["ori"] + w["smooth"] * ls + w["lsmooth"] * lls
                + w["mag"] * (model.D ** 2).mean() + w["col"] * l_col + w["seg"] * l_seg)
        opt.zero_grad()
        loss.backward()
        opt.step()
        if it == int(iters * 0.6):
            for gr in opt.param_groups:
                gr["lr"] *= 0.3
        if log is not None and (it % 100 == 0 or it == iters - 1):
            log(f"  it {it:4d} loss {loss.item():.3f} out {li['out'].item():.3f} cov {li['cov'].item():.3f} ori {li['ori'].item():.3f} col {l_col.item():.4f}")
    return model


def refine(strands, tg: Target, head, torso: Torso, chin_y: float, T=48, T_long=64, iters=500, log=None, seed=0):
    dev = tg.dev
    strands = [np.asarray(s, np.float32) for s in strands]
    iou0, _ = silhouette_iou(torch.from_numpy(resample(strands, T)).to(dev), tg)
    floor, grow_to = length_rule(tg, chin_y)
    P = resample(trim(strands, floor, seed=seed), T)
    if grow_to is not None:
        P = resample(grow(torch.from_numpy(P).to(dev), grow_to, head, torso, seed=seed), T_long)
    model = fit(P, tg, head, torso, iters=iters, log=log, seed=seed)
    Pt = torch.from_numpy(P).to(dev)
    with torch.no_grad():
        Q = torch.cat([model(Pt[i:i + 8000]) for i in range(0, Pt.shape[0], 8000)]).cpu().numpy()
    if floor is not None:
        Q = resample(trim(Q, floor, seed=seed + 1), Q.shape[1])
    iou1, mask = silhouette_iou(torch.from_numpy(Q).to(dev), tg)
    return Q, dict(iou_before=iou0, iou_after=iou1, floor=floor, grow_to=grow_to, mask=mask.cpu().numpy())
