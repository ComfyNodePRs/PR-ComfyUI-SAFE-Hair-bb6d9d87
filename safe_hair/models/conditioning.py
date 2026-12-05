from __future__ import annotations

import os
from typing import Dict

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..render.camera import Cameras
from ..scalp.template import HeadTemplate
from .common import fourier_encode

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def _shift(x: torch.Tensor, dy: int, dx: int, fill: float) -> torch.Tensor:
    B, C, H, W = x.shape
    out = torch.full_like(x, fill)
    ys, yd = (slice(dy, None), slice(0, H - dy)) if dy >= 0 else (slice(0, H + dy), slice(-dy, None))
    xs, xd = (slice(dx, None), slice(0, W - dx)) if dx >= 0 else (slice(0, W + dx), slice(-dx, None))
    out[:, :, ys, xs] = x[:, :, yd, xd]
    return out


def nearest_fill(feat: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    B, C, H, W = feat.shape
    dev = feat.device
    ys, xs = torch.meshgrid(torch.arange(H, device=dev), torch.arange(W, device=dev), indexing="ij")
    coord = torch.stack([ys, xs], 0)[None].expand(B, -1, -1, -1).float()
    BIG = 1e6
    seed = torch.where(valid, coord, torch.full_like(coord, -BIG))
    best = torch.where(valid[:, 0], torch.zeros(B, H, W, device=dev), torch.full((B, H, W), float("inf"), device=dev))
    step = max(H, W) // 2
    while step >= 1:
        for dy in (-step, 0, step):
            for dx in (-step, 0, step):
                if dy == 0 and dx == 0:
                    continue
                cand = _shift(seed, dy, dx, -BIG)
                d = (cand[:, 0] - coord[:, 0]) ** 2 + (cand[:, 1] - coord[:, 1]) ** 2
                d = torch.where(cand[:, 0] < -1, torch.full_like(d, float("inf")), d)
                better = d < best
                best = torch.where(better, d, best)
                seed = torch.where(better[:, None], cand, seed)
        step //= 2
    ok = torch.isfinite(best)
    idx = (seed[:, 0].clamp_min(0).long() * W + seed[:, 1].clamp_min(0).long()).reshape(B, 1, H * W).expand(-1, C, -1)
    filled = torch.gather(feat.reshape(B, C, H * W), 2, idx).reshape(B, C, H, W)
    return torch.where(ok[:, None], filled, torch.zeros_like(filled))


class OfflineImageEncoder(nn.Module):
    def __init__(self, out_ch: int = 768):
        super().__init__()
        ch = [3, 32, 64, 128, 256]
        layers = []
        for i in range(4):
            layers += [nn.Conv2d(ch[i], ch[i + 1], 3, stride=2, padding=1), nn.GroupNorm(8, ch[i + 1]), nn.SiLU()]
        layers += [nn.Conv2d(256, out_ch, 3, stride=2, padding=1)]
        self.net = nn.Sequential(*layers)
        self.embed_dim = out_ch

    def forward(self, x):
        f = self.net(x)
        return f, f.mean(dim=(2, 3))


def load_dino(name: str):
    if name == "none":
        return OfflineImageEncoder(), 768
    local = os.path.join(torch.hub.get_dir(), "facebookresearch_dinov2_main")
    if os.path.isdir(local):
        model = torch.hub.load(local, name, source="local", pretrained=True)
    else:
        model = torch.hub.load("facebookresearch/dinov2", name, pretrained=True, skip_validation=True)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model, model.embed_dim


class ScalpConditioner(nn.Module):
    CAM_DIM = 16

    def __init__(self, template: HeadTemplate, dino: str = "dinov2_vitb14", dino_size: int = 518, pe_freqs: int = 4, dino_train_blocks: int = 0):
        super().__init__()
        self.template = template
        self.dino_size = dino_size
        self.dino_name = dino
        self.backbone, self.feat_dim = load_dino(dino)

        self.dino_train_blocks = dino_train_blocks if dino != "none" else 0
        if self.dino_train_blocks > 0:
            for blk in self.backbone.blocks[-self.dino_train_blocks:]:
                blk.requires_grad_(True)
            self.backbone.norm.requires_grad_(True)
        self.pe_freqs = pe_freqs
        H = template.grid_res
        self.register_buffer("grid_pos", template.grid_pos.reshape(-1, 3), persistent=False)
        self.register_buffer("grid_nrm", template.grid_normal.reshape(-1, 3), persistent=False)
        self.register_buffer("grid_mask", template.uv_mask.reshape(1, 1, H, H), persistent=False)

        uv = template.uv_grid.reshape(-1, 2)
        pos = template.grid_pos.reshape(-1, 3) / 100.0
        nrm = template.grid_normal.reshape(-1, 3)
        pe = torch.cat([fourier_encode(uv, pe_freqs), pos, nrm], dim=-1)
        self.register_buffer("pe", pe.T.reshape(1, -1, H, H) * template.uv_mask[None, None], persistent=False)
        self.register_buffer("mean", torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("std", torch.tensor(IMAGENET_STD).view(1, 3, 1, 1), persistent=False)

    @property
    def out_channels(self) -> int:
        return self.feat_dim + 1 + self.pe.shape[1]

    def train(self, mode: bool = True):
        super().train(mode)
        if self.dino_name != "none":
            self.backbone.eval()
        return self

    def image_features(self, img: torch.Tensor):
        x = (img - self.mean) / self.std
        if self.dino_name == "none":
            return self.backbone(x)
        h = self.dino_size // 14
        if self.dino_train_blocks > 0:
            bb = self.backbone
            n_frozen = len(bb.blocks) - self.dino_train_blocks
            with torch.no_grad():
                x = F.interpolate(x, size=(self.dino_size, self.dino_size), mode="bilinear", align_corners=False)
                x = bb.prepare_tokens_with_masks(x)
                for blk in bb.blocks[:n_frozen]:
                    x = blk(x)
            for blk in bb.blocks[n_frozen:]:
                x = blk(x)
            x = bb.norm(x)
            cls, tok = x[:, 0], x[:, 1 + getattr(bb, "num_register_tokens", 0):]
        else:
            with torch.no_grad():
                x = F.interpolate(x, size=(self.dino_size, self.dino_size), mode="bilinear", align_corners=False)
                out = self.backbone.forward_features(x)
                tok = out["x_norm_patchtokens"]
                cls = out["x_norm_clstoken"]
        feat = tok.transpose(1, 2).reshape(img.shape[0], -1, h, h)
        return feat, cls

    def warp(self, feat: torch.Tensor, cams: Cameras):
        B = feat.shape[0]
        H = self.template.grid_res
        pos = self.grid_pos[None].expand(B, -1, -1)
        px, z = cams.project(pos)
        g = (px / cams.size) * 2 - 1
        inb = (g.abs() <= 1).all(-1) & (z > 0)
        sampled = F.grid_sample(feat, g.reshape(B, 1, -1, 2), mode="bilinear", align_corners=False)[:, :, 0]
        cam_pos = cams.position
        m = self.grid_mask.reshape(-1).bool()
        vis = torch.zeros(B, H * H, dtype=torch.bool, device=feat.device)
        vis[:, m] = self.template.visibility(pos[:, m], cam_pos)
        vis = vis & inb
        feat_uv = sampled.reshape(B, -1, H, H)
        vis = vis.reshape(B, 1, H, H)
        return feat_uv, vis

    def forward(self, img: torch.Tensor, cams: Cameras) -> Dict[str, torch.Tensor]:
        feat, cls = self.image_features(img)
        B = img.shape[0]

        with torch.autocast(device_type=img.device.type, enabled=False):
            feat = feat.float()
            with torch.no_grad():
                feat_uv, vis = self.warp(feat.detach(), cams)
                feat_uv = nearest_fill(feat_uv * vis, vis) * self.grid_mask
            if self.dino_name == "none" or self.dino_train_blocks > 0:
                feat_uv2, _ = self.warp(feat, cams)
                feat_uv = feat_uv + (feat_uv2 - feat_uv2.detach()) * vis
            parts = [feat_uv, vis.float(), self.pe.expand(B, -1, -1, -1)]
            cond = torch.cat(parts, dim=1)
            tokens = feat.flatten(2).transpose(1, 2)
        return dict(cond=cond, cls=cls.float(), vis=vis, feat_uv=feat_uv, tokens=tokens, cam=self.camera_vector(cams))

    @staticmethod
    def camera_vector(cams: Cameras) -> torch.Tensor:
        K = cams.K
        s = float(cams.size)
        intr = torch.stack([K[:, 0, 0] / s, K[:, 1, 1] / s, K[:, 0, 2] / s, K[:, 1, 2] / s], -1)
        return torch.cat([cams.R.reshape(-1, 9), cams.t / 1000.0, intr], -1).float()

    def null_cond(self, B: int, device, cam: torch.Tensor = None, n_tokens: int = None) -> Dict[str, torch.Tensor]:
        H = self.template.grid_res
        parts = [torch.zeros(B, self.feat_dim + 1, H, H, device=device), self.pe.expand(B, -1, -1, -1)]
        n = n_tokens or ((self.dino_size // 14) ** 2 if self.dino_name != "none" else 256)
        return dict(cond=torch.cat(parts, dim=1), cls=torch.zeros(B, self.feat_dim, device=device),
                    tokens=torch.zeros(B, n, self.feat_dim, device=device),
                    cam=cam if cam is not None else torch.zeros(B, self.CAM_DIM, device=device))
