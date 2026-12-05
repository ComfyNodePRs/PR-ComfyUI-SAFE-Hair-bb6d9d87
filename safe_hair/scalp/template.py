from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
import trimesh


@dataclass
class Follicles:
    uv: torch.Tensor
    pos: torch.Tensor
    normal: torch.Tensor
    frame: torch.Tensor
    cell: torch.Tensor

    def to(self, device) -> "Follicles":
        return Follicles(*(getattr(self, f).to(device) for f in ("uv", "pos", "normal", "frame", "cell")))

    def __len__(self):
        return self.uv.shape[0]


def _rot_x(deg: float) -> torch.Tensor:
    a = math.radians(deg)
    c, s = math.cos(a), math.sin(a)
    return torch.tensor([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]], dtype=torch.float32)


class HeadTemplate:
    def __init__(self, grid_res: int = 128, num_follicles: int = 32768, seed: int = 0):
        self.grid_res = grid_res
        self.num_follicles = num_follicles
        self.seed = seed
        self._follicles: Optional[Follicles] = None
        self._uv_mask: Optional[torch.Tensor] = None
        self._mesh: Optional[trimesh.Trimesh] = None
        self._surface_samples = None

    def psi(self, uv: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    def normal(self, uv: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    def uv_in_scalp(self, uv: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    def project_to_scalp(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        raise NotImplementedError

    def sdf(self, x: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    def build_mesh(self) -> trimesh.Trimesh:
        raise NotImplementedError

    @property
    def center(self) -> torch.Tensor:
        return torch.zeros(3)

    def sdf_grad(self, x: torch.Tensor, eps: float = 0.5) -> torch.Tensor:
        g = []
        for i in range(3):
            e = torch.zeros(3, device=x.device)
            e[i] = eps
            g.append(self.sdf(x + e) - self.sdf(x - e))
        g = torch.stack(g, dim=-1)
        return g / (g.norm(dim=-1, keepdim=True) + 1e-9)

    def frame(self, uv: torch.Tensor, eps: float = 1e-3) -> torch.Tensor:
        n = self.normal(uv)
        du = torch.tensor([eps, 0.0], device=uv.device)
        tu = self.psi(uv + du) - self.psi(uv - du)
        tu = tu - (tu * n).sum(-1, keepdim=True) * n
        tu = tu / (tu.norm(dim=-1, keepdim=True) + 1e-9)
        tv = torch.cross(n, tu, dim=-1)
        return torch.stack([tu, tv, n], dim=-2)

    @property
    def uv_grid(self) -> torch.Tensor:
        H = W = self.grid_res
        us = (torch.arange(W, dtype=torch.float32) + 0.5) / W
        vs = (torch.arange(H, dtype=torch.float32) + 0.5) / H
        v, u = torch.meshgrid(vs, us, indexing="ij")
        return torch.stack([u, v], dim=-1)

    @property
    def uv_mask(self) -> torch.Tensor:
        if self._uv_mask is None:
            self._uv_mask = self.uv_in_scalp(self.uv_grid)
        return self._uv_mask

    @property
    def grid_pos(self) -> torch.Tensor:
        return self.psi(self.uv_grid) * self.uv_mask[..., None]

    @property
    def grid_normal(self) -> torch.Tensor:
        return self.normal(self.uv_grid) * self.uv_mask[..., None]

    @property
    def mesh(self) -> trimesh.Trimesh:
        if self._mesh is None:
            self._mesh = self.build_mesh()
        return self._mesh

    def surface_samples(self, n: int = 400_000) -> Tuple[torch.Tensor, torch.Tensor]:
        if self._surface_samples is None or self._surface_samples[0].shape[0] != n:
            pts, fid = trimesh.sample.sample_surface(self.mesh, n, seed=self.seed)
            nrm = self.mesh.face_normals[fid]
            self._surface_samples = (torch.as_tensor(pts, dtype=torch.float32), torch.as_tensor(nrm, dtype=torch.float32))
        return self._surface_samples

    @property
    def follicles(self) -> Follicles:
        if self._follicles is None:
            self._follicles = self._build_follicles()
        return self._follicles

    def cell_areas(self) -> torch.Tensor:
        H = W = self.grid_res
        uv = self.uv_grid
        du = torch.tensor([0.5 / W, 0.0])
        dv = torch.tensor([0.0, 0.5 / H])
        tu = self.psi(uv + du) - self.psi(uv - du)
        tv = self.psi(uv + dv) - self.psi(uv - dv)
        area = torch.cross(tu, tv, dim=-1).norm(dim=-1)
        return (area * self.uv_mask).reshape(-1)

    def _build_follicles(self) -> Follicles:
        g = torch.Generator().manual_seed(self.seed)
        H = W = self.grid_res
        mask = self.uv_mask.reshape(-1)
        cells = torch.nonzero(mask).squeeze(1)
        n_cells = cells.numel()
        R = self.num_follicles
        if R < n_cells:
            raise ValueError(f"num_follicles={R} < scalp cells={n_cells}")
        area = self.cell_areas()[cells].double()
        area = area / area.sum()
        extra = R - n_cells
        quota = area * extra
        counts = 1 + quota.floor().long()
        rem = R - int(counts.sum())
        if rem > 0:
            frac = quota - quota.floor()
            counts[torch.argsort(frac, descending=True)[:rem]] += 1
        cell_of = torch.repeat_interleave(cells, counts)
        jitter = torch.rand(cell_of.numel(), 2, generator=g)
        cu = (cell_of % W).float()
        cv = (cell_of // W).float()
        uv = torch.stack([(cu + jitter[:, 0]) / W, (cv + jitter[:, 1]) / H], dim=-1)
        inside = self.uv_in_scalp(uv)
        centre = torch.stack([(cu + 0.5) / W, (cv + 0.5) / H], dim=-1)
        uv = torch.where(inside[:, None], uv, centre)
        order = torch.argsort(cell_of.double() * 4 + jitter[:, 0].double())
        uv, cell_of = uv[order], cell_of[order]
        return Follicles(uv=uv, pos=self.psi(uv), normal=self.normal(uv), frame=self.frame(uv), cell=cell_of)

    def visibility(self, x: torch.Tensor, cam_pos: torch.Tensor, margin: float = 1.0, max_steps: int = 64) -> torch.Tensor:
        d = cam_pos[..., None, :] - x
        dist = d.norm(dim=-1)
        d = d / (dist[..., None] + 1e-9)
        t = torch.full_like(dist, 2.0 * margin)
        occluded = torch.zeros(dist.shape, dtype=torch.bool, device=x.device)
        active = torch.ones_like(occluded)
        for i in range(max_steps):
            p = x + d * t[..., None]
            s = self.sdf(p.reshape(-1, 3)).reshape(dist.shape)
            occluded |= active & (s < -margin)
            t = t + s.abs().clamp_min(1.0)
            active = active & ~occluded & (t < dist)
            if i % 16 == 15 and not bool(active.any()):
                break
        return ~occluded

    def describe(self) -> str:
        return f"{self.__class__.__name__}(grid={self.grid_res}, R={self.num_follicles}, scalp_cells={int(self.uv_mask.sum())})"


def sphere_dir_to_uv(p: torch.Tensor) -> torch.Tensor:
    u = torch.acos((p[..., 0] / (p[..., 0] ** 2 + (p[..., 1] + 1) ** 2).sqrt().clamp_min(1e-9)).clamp(-1, 1)) / math.pi
    v = torch.acos((p[..., 2] / (p[..., 2] ** 2 + (p[..., 1] + 1) ** 2).sqrt().clamp_min(1e-9)).clamp(-1, 1)) / math.pi
    return torch.stack([u, v], dim=-1)


def sphere_uv_to_dir(uv: torch.Tensor) -> torch.Tensor:
    a = uv.clamp(1e-4, 1 - 1e-4) * math.pi
    cot_u = 1.0 / torch.tan(a[..., 0])
    cot_v = 1.0 / torch.tan(a[..., 1])
    h = 2.0 / (cot_u**2 + cot_v**2 + 1.0)
    return torch.stack([h * cot_u, h - 1.0, h * cot_v], dim=-1)


class MeshScalpTemplate(HeadTemplate):
    def __init__(self, cache_path: str, **kw):
        super().__init__(**kw)
        d = np.load(cache_path)
        self.cache_path = cache_path
        self.vertices = d["vertices"].astype(np.float32)
        self.faces = d["faces"].astype(np.int64)
        self._centre = torch.as_tensor(d["centre"], dtype=torch.float32)
        self.bounds = torch.as_tensor(d["bounds"], dtype=torch.float32)
        self.pos_lut = torch.as_tensor(d["pos_lut"], dtype=torch.float32)
        self.nrm_lut = torch.as_tensor(d["nrm_lut"], dtype=torch.float32)
        self.mask_lut = torch.as_tensor(d["mask_lut"].astype(np.float32))
        self.sdf_grid = torch.as_tensor(d["sdf"], dtype=torch.float32)
        self.sdf_lo = torch.as_tensor(d["sdf_lo"], dtype=torch.float32)
        self.sdf_hi = torch.as_tensor(d["sdf_hi"], dtype=torch.float32)
        self.src_scale = float(d["src_scale"])
        self.src_offset = d["src_offset"].astype(np.float32)
        self._dev_cache = {}

    def _on(self, name: str, device) -> torch.Tensor:
        key = (name, str(device))
        if key not in self._dev_cache:
            self._dev_cache[key] = getattr(self, name).to(device)
        return self._dev_cache[key]

    @property
    def center(self) -> torch.Tensor:
        return self._centre

    def to_canonical(self, x: np.ndarray) -> np.ndarray:
        return (self.src_scale * (np.asarray(x, np.float32) - self.src_offset)).astype(np.float32)

    def from_canonical(self, x: np.ndarray) -> np.ndarray:
        return (np.asarray(x, np.float32) / self.src_scale + self.src_offset).astype(np.float32)

    def _lut(self, name: str, uv: torch.Tensor, mode: str = "bilinear") -> torch.Tensor:
        lut = self._on(name, uv.device)
        if lut.dim() == 2:
            lut = lut[..., None]
        shp = uv.shape[:-1]
        g = (uv.reshape(1, 1, -1, 2) * 2 - 1).to(lut.dtype)
        out = F.grid_sample(lut.permute(2, 0, 1)[None], g, mode=mode, padding_mode="border", align_corners=False)
        return out[0, :, 0].T.reshape(*shp, -1)

    def psi(self, uv: torch.Tensor) -> torch.Tensor:
        return self._lut("pos_lut", uv)

    def normal(self, uv: torch.Tensor) -> torch.Tensor:
        n = self._lut("nrm_lut", uv)
        return n / (n.norm(dim=-1, keepdim=True) + 1e-9)

    def uv_in_scalp(self, uv: torch.Tensor) -> torch.Tensor:
        inside = ((uv >= 0) & (uv <= 1)).all(-1)
        return inside & (self._lut("mask_lut", uv, mode="nearest")[..., 0] > 0.5)

    def point_to_uv(self, x: torch.Tensor) -> torch.Tensor:
        p = x - self._on("_centre", x.device)
        p = p / (p.norm(dim=-1, keepdim=True) + 1e-9)
        raw = sphere_dir_to_uv(p)
        b = self._on("bounds", x.device)
        return torch.stack([(raw[..., 0] - b[0]) / (b[1] - b[0]), (raw[..., 1] - b[2]) / (b[3] - b[2])], dim=-1)

    def project_to_scalp(self, x: torch.Tensor):
        uv = self.point_to_uv(x)
        p = self.psi(uv.clamp(0, 1))
        return p, uv, (x - p).norm(dim=-1)

    def sdf(self, x: torch.Tensor) -> torch.Tensor:
        lo, hi = self._on("sdf_lo", x.device), self._on("sdf_hi", x.device)
        g = ((x - lo) / (hi - lo) * 2 - 1).reshape(1, 1, 1, -1, 3)
        vol = self._on("sdf_grid", x.device)[None, None]
        out = F.grid_sample(vol, g.to(vol.dtype), mode="bilinear", padding_mode="border", align_corners=True).reshape(x.shape[:-1])

        excess = torch.maximum(lo - x, x - hi).clamp_min(0).norm(dim=-1)
        return out + excess

    def build_mesh(self) -> trimesh.Trimesh:
        return trimesh.Trimesh(self.vertices, self.faces, process=False)


class ProceduralHeadTemplate(HeadTemplate):
    def __init__(self, semi_axes=(75.0, 95.0, 88.0), neck_radius=45.0, neck_bottom=-220.0, neck_offset_z=-12.0, tilt_deg=10.0, theta_ref_deg=130.0, hairline=(95.0, -30.0), **kw):
        super().__init__(**kw)
        self.a = torch.tensor(semi_axes, dtype=torch.float32)
        self.neck_radius = neck_radius
        self.neck_bottom = neck_bottom
        self.neck_offset_z = neck_offset_z
        self.theta_ref = math.radians(theta_ref_deg)
        self.hair_base = math.radians(hairline[0])
        self.hair_amp = math.radians(hairline[1])
        self.R_tilt = _rot_x(-tilt_deg)

    def to_canonical(self, x):
        return np.asarray(x, np.float32)

    def from_canonical(self, x):
        return np.asarray(x, np.float32)

    def _uv_to_angles(self, uv):
        d = (uv - 0.5) * 2.0
        r = d.norm(dim=-1)
        return r * self.theta_ref, torch.atan2(d[..., 1], d[..., 0]), r

    def _angles_to_uv(self, theta, phi):
        r = theta / self.theta_ref
        return torch.stack([0.5 + 0.5 * r * torch.cos(phi), 0.5 + 0.5 * r * torch.sin(phi)], dim=-1)

    def _radial(self, dir_w):
        a = self.a.to(dir_w.device)
        return dir_w / ((dir_w / a) ** 2).sum(-1, keepdim=True).clamp_min(1e-12).sqrt()

    def psi(self, uv):
        theta, phi, _ = self._uv_to_angles(uv)
        st = torch.sin(theta)
        dir_t = torch.stack([st * torch.cos(phi), torch.cos(theta), st * torch.sin(phi)], dim=-1)
        return self._radial(dir_t @ self.R_tilt.to(uv.device).T)

    def normal_at(self, p):
        n = p / (self.a.to(p.device) ** 2)
        return n / (n.norm(dim=-1, keepdim=True) + 1e-9)

    def normal(self, uv):
        return self.normal_at(self.psi(uv))

    def uv_in_scalp(self, uv):
        theta, phi, r = self._uv_to_angles(uv)
        return (r <= 1.0) & (theta <= self.hair_base + self.hair_amp * torch.sin(phi))

    def point_to_uv(self, p):
        dir_t = p @ self.R_tilt.to(p.device)
        dir_t = dir_t / (dir_t.norm(dim=-1, keepdim=True) + 1e-9)
        return self._angles_to_uv(torch.acos(dir_t[..., 1].clamp(-1, 1)), torch.atan2(dir_t[..., 2], dir_t[..., 0]))

    def project_to_scalp(self, x, iters: int = 4):
        p = self._radial(x)
        for _ in range(iters):
            n = self.normal_at(p)
            p = self._radial(x - ((x - p) * n).sum(-1, keepdim=True) * n)
        return p, self.point_to_uv(p), (x - p).norm(dim=-1)

    def sdf(self, x):
        a = self.a.to(x.device)
        k0 = (x / a).norm(dim=-1)
        k1 = (x / (a * a)).norm(dim=-1).clamp_min(1e-9)
        s_ell = torch.where(k0 < 0.25, (k0 - 1.0) * a.min(), k0 * (k0 - 1.0) / k1)
        q = x.clone()
        q[..., 2] = q[..., 2] - self.neck_offset_z
        dr = torch.stack([q[..., 0], q[..., 2]], dim=-1).norm(dim=-1) - self.neck_radius
        dy = torch.maximum(q[..., 1], self.neck_bottom - q[..., 1])
        s_neck = torch.stack([dr.clamp_min(0), dy.clamp_min(0)], dim=-1).norm(dim=-1) + torch.minimum(torch.maximum(dr, dy), torch.zeros_like(dr))
        return torch.minimum(s_ell, s_neck)

    def visibility(self, x, cam_pos, margin: float = 1.0, max_steps: int = 64):
        return ((cam_pos[..., None, :] - x) * self.normal_at(x)).sum(-1) > 0

    def build_mesh(self):
        sph = trimesh.creation.icosphere(subdivisions=5, radius=1.0)
        sph.apply_scale(self.a.numpy())
        h = -self.neck_bottom
        T = trimesh.transformations.rotation_matrix(math.radians(90), [1, 0, 0])
        neck = trimesh.creation.cylinder(radius=self.neck_radius, height=h, sections=64, transform=T)
        neck.apply_translation([0.0, -h / 2.0, self.neck_offset_z])
        return trimesh.util.concatenate([sph, neck])


def build_template(cfg) -> HeadTemplate:
    kind = cfg.get("kind", "mesh")
    common = dict(grid_res=int(cfg.get("grid_res", 128)), num_follicles=int(cfg.get("num_follicles", 32768)), seed=int(cfg.get("seed", 0)))
    if kind == "procedural":
        return ProceduralHeadTemplate(**common)
    if kind == "mesh":
        return MeshScalpTemplate(str(cfg["cache"]), **common)
    raise ValueError(f"unknown template kind {kind}")
