from __future__ import annotations

from typing import Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..data.canonicalize import LENGTH_SCALE, integrate_strand
from ..scalp.template import HeadTemplate
from .common import MLP, fourier_encode


class FollicleDecoder(nn.Module):
    def __init__(
        self,
        template: HeadTemplate,
        latent_ch: int = 64,
        T: int = 32,
        hidden: int = 256,
        n_layers: int = 4,
        pe_freqs: int = 6,
        local_frame: bool = True,
        desc_dim: int = 2,
    ):
        super().__init__()
        fol = template.follicles
        self.T = T
        self.desc_dim = desc_dim
        self.local_frame = local_frame
        self.register_buffer("fol_uv", fol.uv, persistent=False)
        self.register_buffer("fol_pos", fol.pos, persistent=False)
        self.register_buffer("fol_normal", fol.normal, persistent=False)
        self.register_buffer("fol_frame", fol.frame, persistent=False)
        self.agg = nn.Sequential(nn.Conv2d(latent_ch, latent_ch * 2, 3, padding=1), nn.SiLU(), nn.Conv2d(latent_ch * 2, latent_ch, 3, padding=1))
        pe_dim = 2 + 2 * 2 * pe_freqs
        in_dim = latent_ch + pe_dim + 3 + 3
        self.pe_freqs = pe_freqs
        self.n_seg = T - 1
        out_dim = 1 + 1 + self.n_seg + self.n_seg * 3 + desc_dim
        self.mlp = MLP(in_dim, hidden, out_dim, n_layers=n_layers)
        self._init_heads()

    def _init_heads(self):
        last = self.mlp.net[-1]
        nn.init.normal_(last.weight, std=1e-3)
        with torch.no_grad():
            last.bias.zero_()
            last.bias[1] = 0.54
            off = 2 + self.n_seg
            b = last.bias[off : off + self.n_seg * 3].view(self.n_seg, 3)
            b[:, 2] = 1.0 if self.local_frame else 0.0
            if not self.local_frame:
                b[:, 1] = 1.0

    def query(self, Z: torch.Tensor, uv: torch.Tensor) -> torch.Tensor:
        Za = Z + self.agg(Z)
        g = (uv * 2 - 1).unsqueeze(1)
        return F.grid_sample(Za, g, mode="bilinear", align_corners=False)[:, :, 0].transpose(1, 2)

    def forward(self, Z: torch.Tensor, fol_idx: Optional[torch.Tensor] = None) -> Dict[str, torch.Tensor]:
        B = Z.shape[0]
        if fol_idx is None:
            fol_idx = torch.arange(self.fol_uv.shape[0], device=Z.device)
        uv = self.fol_uv[fol_idx]
        pos = self.fol_pos[fol_idx]
        nrm = self.fol_normal[fol_idx]
        frame = self.fol_frame[fol_idx]
        N = uv.shape[0]
        h = self.query(Z, uv[None].expand(B, -1, -1))
        pe = fourier_encode(uv, self.pe_freqs)[None].expand(B, -1, -1)
        extra = torch.cat([pos / 100.0, nrm], dim=-1)[None].expand(B, -1, -1)
        out = self.mlp(torch.cat([h, pe, extra], dim=-1))
        occ_logit = out[..., 0]
        L = F.softplus(out[..., 1]) * LENGTH_SCALE
        q = torch.softmax(out[..., 2 : 2 + self.n_seg], dim=-1)
        off = 2 + self.n_seg
        d = out[..., off : off + self.n_seg * 3].reshape(B, N, self.n_seg, 3)
        d = d / (d.norm(dim=-1, keepdim=True) + 1e-6)
        if self.local_frame:
            d = torch.einsum("bnsk,nkj->bnsj", d, frame)
        desc = out[..., off + self.n_seg * 3 :]
        root = pos[None].expand(B, -1, -1)
        pts = integrate_strand(root, L, q, d)
        return dict(occ_logit=occ_logit, occ=torch.sigmoid(occ_logit), L=L, q=q, d=d, desc=desc, pts=pts, fol_idx=fol_idx)
