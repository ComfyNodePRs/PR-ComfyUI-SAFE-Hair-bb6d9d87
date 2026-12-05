from __future__ import annotations

import torch
import torch.nn as nn

from .common import ResBlock, norm_layer


class FieldEncoder(nn.Module):
    def __init__(self, in_ch: int, latent_ch: int = 64, hidden: int = 128, n_blocks: int = 4):
        super().__init__()
        self.stem = nn.Conv2d(in_ch, hidden, 3, padding=1)
        blocks = []
        for i in range(n_blocks):
            blocks.append(ResBlock(hidden, hidden))
        self.blocks = nn.ModuleList(blocks)

        self.ctx = nn.Sequential(nn.Conv2d(hidden, hidden, 3, padding=2, dilation=2), nn.SiLU(), nn.Conv2d(hidden, hidden, 3, padding=4, dilation=4), nn.SiLU())
        self.out = nn.Sequential(norm_layer(hidden), nn.SiLU(), nn.Conv2d(hidden, latent_ch * 2, 1))
        self.latent_ch = latent_ch

    def forward(self, raw: torch.Tensor):
        h = self.stem(raw)
        for b in self.blocks:
            h = b(h)
        h = h + self.ctx(h)
        mu, logvar = self.out(h).chunk(2, dim=1)
        logvar = logvar.clamp(-30, 20)
        return mu, logvar

    @staticmethod
    def sample(mu, logvar, deterministic: bool = False):
        if deterministic:
            return mu
        return mu + torch.randn_like(mu) * torch.exp(0.5 * logvar)

    @staticmethod
    def kl(mu, logvar, mask=None):
        kl = 0.5 * (mu.pow(2) + logvar.exp() - 1.0 - logvar)
        if mask is not None:
            kl = kl * mask
            return kl.sum() / (mask.sum() * mu.shape[1] + 1e-6)
        return kl.mean()
