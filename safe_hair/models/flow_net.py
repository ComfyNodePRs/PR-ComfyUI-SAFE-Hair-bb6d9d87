from __future__ import annotations

from typing import List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from .common import AttnBlock, CrossAttnBlock, ResBlock, norm_layer, timestep_embedding


class Downsample(nn.Module):
    def __init__(self, ch):
        super().__init__()
        self.conv = nn.Conv2d(ch, ch, 3, stride=2, padding=1)

    def forward(self, x):
        return self.conv(x)


class Upsample(nn.Module):
    def __init__(self, ch):
        super().__init__()
        self.conv = nn.Conv2d(ch, ch, 3, padding=1)

    def forward(self, x):
        return self.conv(F.interpolate(x, scale_factor=2, mode="nearest"))


class FlowUNet(nn.Module):
    def __init__(
        self,
        latent_ch: int = 64,
        cond_in_ch: int = 0,
        cls_dim: int = 768,
        base_ch: int = 128,
        ch_mult: List[int] = (1, 2, 3, 4),
        attn_levels: List[int] = (2, 3),
        cond_ch: int = 128,
        n_res_blocks: int = 2,
        dropout: float = 0.0,
        ctx_dim: int = 0,
        cam_dim: int = 0,
        ctx_ch: int = 512,
    ):
        super().__init__()
        self.latent_ch = latent_ch
        emb_dim = base_ch * 4
        self.t_emb = nn.Sequential(nn.Linear(base_ch, emb_dim), nn.SiLU(), nn.Linear(emb_dim, emb_dim))
        self.cls_emb = nn.Sequential(nn.LayerNorm(cls_dim), nn.Linear(cls_dim, emb_dim)) if cls_dim > 0 else None
        self.base_ch = base_ch
        self.cond_proj = nn.Sequential(nn.Conv2d(cond_in_ch, cond_ch, 1), nn.SiLU(), nn.Conv2d(cond_ch, cond_ch, 3, padding=1)) if cond_in_ch > 0 else None
        in_ch = latent_ch + (cond_ch if cond_in_ch > 0 else 0)
        self.stem = nn.Conv2d(in_ch, base_ch, 3, padding=1)
        self.ctx_dim = ctx_dim
        self.xattn = nn.ModuleDict()
        if ctx_dim > 0:
            self.ctx_proj = nn.Sequential(nn.LayerNorm(ctx_dim), nn.Linear(ctx_dim, ctx_ch))
            self.cam_tok = nn.Sequential(nn.Linear(cam_dim, ctx_ch), nn.SiLU(), nn.Linear(ctx_ch, ctx_ch))
            self.cam_emb = nn.Sequential(nn.Linear(cam_dim, emb_dim), nn.SiLU(), nn.Linear(emb_dim, emb_dim))
            nn.init.zeros_(self.cam_emb[-1].weight)
            nn.init.zeros_(self.cam_emb[-1].bias)

        chs = [base_ch * m for m in ch_mult]
        self.down = nn.ModuleList()
        skip_chs = [base_ch]
        ch = base_ch
        for lvl, out_ch in enumerate(chs):
            blocks = nn.ModuleList()
            for _ in range(n_res_blocks):
                blocks.append(ResBlock(ch, out_ch, emb_dim, dropout))
                ch = out_ch
                if lvl in attn_levels:
                    blocks.append(AttnBlock(ch))
                    if ctx_dim > 0:
                        self.xattn[f"d{lvl}_{len(blocks) - 1}"] = CrossAttnBlock(ch, ctx_ch)
                skip_chs.append(ch)
            down = Downsample(ch) if lvl < len(chs) - 1 else None
            self.down.append(nn.ModuleDict(dict(blocks=blocks, down=down if down is not None else nn.Identity())))
            if down is not None:
                skip_chs.append(ch)
        self.mid = nn.ModuleList([ResBlock(ch, ch, emb_dim, dropout), AttnBlock(ch), ResBlock(ch, ch, emb_dim, dropout)])
        if ctx_dim > 0:
            self.xattn["mid"] = CrossAttnBlock(ch, ctx_ch)
        self.up = nn.ModuleList()
        for lvl in reversed(range(len(chs))):
            out_ch = chs[lvl]
            blocks = nn.ModuleList()
            for _ in range(n_res_blocks + 1):
                blocks.append(ResBlock(ch + skip_chs.pop(), out_ch, emb_dim, dropout))
                ch = out_ch
                if lvl in attn_levels:
                    blocks.append(AttnBlock(ch))
                    if ctx_dim > 0:
                        self.xattn[f"u{lvl}_{len(blocks) - 1}"] = CrossAttnBlock(ch, ctx_ch)
            up = Upsample(ch) if lvl > 0 else nn.Identity()
            self.up.append(nn.ModuleDict(dict(blocks=blocks, up=up)))
        self.out = nn.Sequential(norm_layer(ch), nn.SiLU(), nn.Conv2d(ch, latent_ch, 3, padding=1))
        nn.init.zeros_(self.out[-1].weight)
        nn.init.zeros_(self.out[-1].bias)
        self.has_down = [lvl < len(chs) - 1 for lvl in range(len(chs))]
        self.up_lvls = list(reversed(range(len(chs))))

    @staticmethod
    def _pos2d(h: int, w: int, dim: int, device) -> torch.Tensor:
        ys, xs = torch.meshgrid(torch.linspace(-1, 1, h, device=device), torch.linspace(-1, 1, w, device=device), indexing="ij")
        f = torch.exp(torch.linspace(0, 5, dim // 4, device=device))
        a = torch.cat([ys.reshape(-1, 1) * f, xs.reshape(-1, 1) * f], 1) * 3.14159
        return torch.cat([a.sin(), a.cos()], 1)

    def context(self, tokens: torch.Tensor, cam: torch.Tensor) -> torch.Tensor:
        n = tokens.shape[1]
        side = int(round(n ** 0.5))
        ctx = self.ctx_proj(tokens) + self._pos2d(side, side, self.ctx_proj[1].out_features, tokens.device)[None]
        return torch.cat([ctx, self.cam_tok(cam)[:, None]], 1)

    def forward(self, z: torch.Tensor, t: torch.Tensor, cond: Optional[torch.Tensor] = None, cls: Optional[torch.Tensor] = None, tokens: Optional[torch.Tensor] = None, cam: Optional[torch.Tensor] = None) -> torch.Tensor:
        emb = self.t_emb(timestep_embedding(t, self.base_ch))
        if self.cls_emb is not None and cls is not None:
            emb = emb + self.cls_emb(cls)
        ctx = None
        if self.ctx_dim > 0:
            emb = emb + self.cam_emb(cam)
            ctx = self.context(tokens, cam)
        x = z
        if self.cond_proj is not None:
            x = torch.cat([z, self.cond_proj(cond)], dim=1)
        h = self.stem(x)
        skips = [h]
        for lvl, stage in enumerate(self.down):
            for i, blk in enumerate(stage["blocks"]):
                h = blk(h, emb) if isinstance(blk, ResBlock) else blk(h)
                if ctx is not None and f"d{lvl}_{i}" in self.xattn:
                    h = self.xattn[f"d{lvl}_{i}"](h, ctx)
                if isinstance(blk, ResBlock):
                    skips.append(h)
            if self.has_down[lvl]:
                h = stage["down"](h)
                skips.append(h)
        h = self.mid[0](h, emb)
        h = self.mid[1](h)
        if ctx is not None:
            h = self.xattn["mid"](h, ctx)
        h = self.mid[2](h, emb)
        for lvl, stage in zip(self.up_lvls, self.up):
            for i, blk in enumerate(stage["blocks"]):
                if isinstance(blk, ResBlock):
                    h = blk(torch.cat([h, skips.pop()], dim=1), emb)
                else:
                    h = blk(h)
                if ctx is not None and f"u{lvl}_{i}" in self.xattn:
                    h = self.xattn[f"u{lvl}_{i}"](h, ctx)
            h = stage["up"](h)
        return self.out(h)
