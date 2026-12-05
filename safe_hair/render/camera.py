from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Optional, Sequence

import torch


@dataclass
class Cameras:
    R: torch.Tensor
    t: torch.Tensor
    K: torch.Tensor
    size: int

    def to(self, device) -> "Cameras":
        return Cameras(self.R.to(device), self.t.to(device), self.K.to(device), self.size)

    def __len__(self):
        return self.R.shape[0]

    def __getitem__(self, i) -> "Cameras":
        if isinstance(i, int):
            i = slice(i, i + 1)
        return Cameras(self.R[i], self.t[i], self.K[i], self.size)

    @property
    def position(self) -> torch.Tensor:
        return -(self.R.transpose(1, 2) @ self.t[..., None])[..., 0]

    def transform(self, x: torch.Tensor) -> torch.Tensor:
        return torch.einsum("bij,bnj->bni", self.R, x) + self.t[:, None]

    def project(self, x: torch.Tensor):
        xc = self.transform(x)
        z = xc[..., 2]
        uv = xc[..., :2] / z.clamp_min(1e-6)[..., None]
        px = torch.stack([uv[..., 0] * self.K[:, 0, 0, None] + self.K[:, 0, 2, None], uv[..., 1] * self.K[:, 1, 1, None] + self.K[:, 1, 2, None]], dim=-1)
        return px, z

    @staticmethod
    def stack(cams: Sequence["Cameras"]) -> "Cameras":
        return Cameras(torch.cat([c.R for c in cams]), torch.cat([c.t for c in cams]), torch.cat([c.K for c in cams]), cams[0].size)

    @staticmethod
    def from_json(path: str, size: Optional[int] = None) -> "Cameras":
        with open(path) as f:
            c = json.load(f)
        src = int(c.get("size", size or 512))
        K = torch.tensor(c["K"], dtype=torch.float32)
        if size is not None and size != src:
            K[:2] *= size / src
        return Cameras(torch.tensor(c["R"], dtype=torch.float32)[None], torch.tensor(c["t"], dtype=torch.float32)[None], K[None], size or src)


def look_at(pos: torch.Tensor, target: torch.Tensor, up=(0.0, 1.0, 0.0)):
    up = torch.tensor(up, dtype=pos.dtype, device=pos.device)[None].expand_as(pos)
    z = target - pos
    z = z / (z.norm(dim=-1, keepdim=True) + 1e-9)
    x = torch.cross(z, up, dim=-1)
    x = x / (x.norm(dim=-1, keepdim=True) + 1e-9)
    y = torch.cross(z, x, dim=-1)
    R = torch.stack([x, y, z], dim=1)
    return R, -(R @ pos[..., None])[..., 0]


def make_cameras(yaw_deg, pitch_deg, fov_deg=15.0, head_fill=0.55, head_height: float = 230.0, size: int = 512, target=(0.0, 50.0, 0.0), shift=None, device="cpu") -> Cameras:
    yaw = torch.deg2rad(torch.as_tensor(yaw_deg, dtype=torch.float32, device=device).reshape(-1))
    B = yaw.shape[0]
    pitch = torch.deg2rad(torch.as_tensor(pitch_deg, dtype=torch.float32, device=device).reshape(-1)).expand(B)
    fov = torch.deg2rad(torch.as_tensor(fov_deg, dtype=torch.float32, device=device).reshape(-1)).expand(B)
    fill = torch.as_tensor(head_fill, dtype=torch.float32, device=device).reshape(-1).expand(B)
    dist = (head_height / fill) * 0.5 / torch.tan(fov / 2)
    tgt = torch.as_tensor(target, dtype=torch.float32, device=device)
    tgt = tgt[None].expand(B, -1) if tgt.dim() == 1 else tgt
    pos = tgt + dist[:, None] * torch.stack([torch.sin(yaw) * torch.cos(pitch), torch.sin(pitch), torch.cos(yaw) * torch.cos(pitch)], dim=-1)
    R, t = look_at(pos, tgt)
    focal = 0.5 * size / torch.tan(fov / 2)
    K = torch.zeros(B, 3, 3, device=device)
    K[:, 0, 0] = focal
    K[:, 1, 1] = focal
    K[:, 0, 2] = size / 2.0
    K[:, 1, 2] = size / 2.0
    K[:, 2, 2] = 1.0
    if shift is not None:
        K[:, 0, 2] += shift[:, 0] * size
        K[:, 1, 2] += shift[:, 1] * size
    return Cameras(R, t, K, size)


def eval_cameras(rc, yaw_deg, pitch_deg=None, device="cpu") -> Cameras:
    yaw = list(yaw_deg)
    pitch = [0.0] * len(yaw) if pitch_deg is None else list(pitch_deg)
    target = tuple(rc.get("eval_target") or rc.target)
    return make_cameras(yaw, pitch, 15.0, float(rc.get("eval_fill", 0.55)), float(rc.head_height), int(rc.size), target, device=device)


def canonical_camera(rc, device="cpu") -> Cameras:
    return eval_cameras(rc, [0.0], device=device)




def random_cameras(B: int, rc, device="cpu", generator: Optional[torch.Generator] = None) -> Cameras:
    g = generator

    def U(lo, hi, n=B):
        return lo + (hi - lo) * torch.rand(n, generator=g)

    wide = torch.rand(B, generator=g) < float(rc.yaw_wide_prob)
    yaw = torch.where(wide, U(-rc.yaw_wide_range, rc.yaw_wide_range), U(-rc.yaw_range, rc.yaw_range))
    pitch = U(-rc.pitch_range, rc.pitch_range)
    fov = U(*rc.fov_range)
    fill = U(*rc.head_fill)
    shift = (torch.rand(B, 2, generator=g) * 2 - 1) * float(rc.shift)
    target = torch.tensor(tuple(rc.target), dtype=torch.float32)[None].repeat(B, 1)
    if rc.get("target_y_range"):
        half_window = 0.5 * float(rc.head_height) / fill
        crown = float(rc.target[1]) + 0.5 * float(rc.head_height) + 25.0
        target[:, 1] = torch.maximum(U(*rc.target_y_range), crown - half_window)
    return make_cameras(yaw, pitch, fov, fill, float(rc.head_height), int(rc.size), target.to(device), shift.to(device), device=device)


