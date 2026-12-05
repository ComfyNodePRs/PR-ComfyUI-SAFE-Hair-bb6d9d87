from __future__ import annotations

from typing import Dict, Optional

import torch
import torch.nn as nn
from omegaconf import DictConfig, OmegaConf

from .data.canonicalize import build_raw_field, raw_field_channels
from .models.conditioning import ScalpConditioner
from .models.field_ae import FieldEncoder
from .models.flow_net import FlowUNet
from .models.follicle_decoder import FollicleDecoder
from .scalp.template import HeadTemplate, build_template


def shift_timesteps(t: torch.Tensor, shift: float) -> torch.Tensor:
    if shift == 1.0:
        return t
    return t / (t + shift * (1 - t))


class SafeHair(nn.Module):
    def __init__(self, cfg: DictConfig, template: HeadTemplate, with_flow: bool = False):
        super().__init__()
        self.cfg = cfg
        self.template = template
        T = int(cfg.data.T)
        Cz = int(cfg.model.latent_ch)
        self.T = T
        self.latent_ch = Cz
        dcfg = cfg.model.decoder
        self.encoder = FieldEncoder(raw_field_channels(T), Cz, int(cfg.model.ae.hidden), int(cfg.model.ae.n_blocks))
        self.decoder = FollicleDecoder(template, Cz, T, int(dcfg.hidden), int(dcfg.n_layers), int(dcfg.pe_freqs), bool(dcfg.local_frame), int(dcfg.desc_dim))
        self.register_buffer("latent_mean", torch.zeros(Cz))
        self.register_buffer("latent_std", torch.ones(Cz))
        fol = template.follicles
        self.register_buffer("fol_cell", fol.cell, persistent=False)
        self.register_buffer("fol_frame", fol.frame, persistent=False)
        self.register_buffer("fol_normal", fol.normal, persistent=False)
        self.register_buffer("uv_mask", template.uv_mask, persistent=False)
        self.conditioner: Optional[ScalpConditioner] = None
        self.flow: Optional[FlowUNet] = None
        if with_flow:
            fcfg = cfg.model.flow
            self.conditioner = ScalpConditioner(
                template,
                str(fcfg.dino),
                int(fcfg.get("dino_size", 518)),
                pe_freqs=int(fcfg.cond_pe_freqs),
                dino_train_blocks=int(fcfg.get("dino_train_blocks", 0)),
            )
            self.flow = FlowUNet(
                latent_ch=Cz,
                cond_in_ch=self.conditioner.out_channels,
                cls_dim=self.conditioner.feat_dim,
                base_ch=int(fcfg.base_ch),
                ch_mult=list(fcfg.ch_mult),
                attn_levels=list(fcfg.attn_levels),
                cond_ch=int(fcfg.cond_ch),
                n_res_blocks=int(fcfg.n_res_blocks),
                dropout=float(fcfg.dropout),
                ctx_dim=self.conditioner.feat_dim if bool(fcfg.get("ctx_attn", False)) else 0,
                cam_dim=ScalpConditioner.CAM_DIM,
                ctx_ch=int(fcfg.get("ctx_ch", 512)),
            )

    def raw_field(self, occ: torch.Tensor, pts: torch.Tensor) -> torch.Tensor:
        frame = self.fol_frame if bool(self.cfg.model.decoder.local_frame) else None
        return build_raw_field(occ, pts, self.fol_cell, self.uv_mask, self.template.grid_res, frame)

    def encode(self, raw: torch.Tensor, deterministic: bool = True):
        mu, logvar = self.encoder(raw)
        return FieldEncoder.sample(mu, logvar, deterministic), mu, logvar

    def normalize(self, z: torch.Tensor) -> torch.Tensor:
        return (z - self.latent_mean[None, :, None, None]) / self.latent_std[None, :, None, None]

    def denormalize(self, zn: torch.Tensor) -> torch.Tensor:
        return zn * self.latent_std[None, :, None, None] + self.latent_mean[None, :, None, None]

    def decode(self, z: torch.Tensor, fol_idx: Optional[torch.Tensor] = None) -> Dict[str, torch.Tensor]:
        return self.decoder(z, fol_idx)

    def velocity(self, zt, t, cond: Dict[str, torch.Tensor]):
        return self.flow(zt, t, cond["cond"], cond["cls"], cond.get("tokens"), cond.get("cam"))

    @torch.no_grad()
    def sample_latent(self, cond: Dict[str, torch.Tensor], steps: int = 20, cfg_scale: float = 1.0, generator: Optional[torch.Generator] = None, z0: Optional[torch.Tensor] = None, t_shift: Optional[float] = None, t_start: Optional[float] = None) -> torch.Tensor:
        B = cond["cond"].shape[0]
        H = self.template.grid_res
        dev = cond["cond"].device
        t_start = float(self.cfg.infer.get("t_start", 0.0)) if t_start is None else float(t_start)
        z = torch.randn(B, self.latent_ch, H, H, generator=generator, device=dev) if z0 is None else z0
        null = self.conditioner.null_cond(B, dev, cond.get("cam"), cond["tokens"].shape[1]) if cfg_scale != 1.0 else None
        s = float(self.cfg.model.flow.get("t_shift", 1.0)) if t_shift is None else float(t_shift)
        ts = shift_timesteps(torch.linspace(0, 1, steps + 1, device=dev), s)
        if t_start > 0:
            est = z + self.velocity(z, torch.zeros(B, device=dev), cond)
            if t_start >= 1:
                return est
            noise = torch.randn(B, self.latent_ch, H, H, generator=generator, device=dev)
            z = (1 - t_start) * noise + t_start * est.to(noise.dtype)
            ts = t_start + (1 - t_start) * ts
        for i in range(steps):
            t = ts[i].expand(B)
            v = self.velocity(z, t, cond)
            if null is not None:
                v_u = self.velocity(z, t, null)
                v = v_u + cfg_scale * (v - v_u)
            z = z + (ts[i + 1] - ts[i]) * v
        return z

    @torch.no_grad()
    def reconstruct(self, image: torch.Tensor, cams, steps: int = 20, cfg_scale: float = 1.0, seed: int = 0) -> Dict[str, torch.Tensor]:
        cond = self.conditioner(image, cams)
        gen = torch.Generator(device=image.device).manual_seed(seed)
        zn = self.sample_latent(cond, steps, cfg_scale, generator=gen)
        out = self.decode(self.denormalize(zn))
        out["latent"] = zn
        out["vis"] = cond["vis"]
        return out

    @property
    def backbone_trained(self) -> bool:
        return self.conditioner is not None and (self.cfg.model.flow.dino == "none" or self.conditioner.dino_train_blocks > 0)

    def state_for_ckpt(self) -> dict:
        return {k: v for k, v in self.state_dict().items() if not k.startswith("conditioner.backbone.") or self.backbone_trained}

    def load_ckpt_state(self, sd: dict, strict: bool = False):
        missing, unexpected = self.load_state_dict(sd, strict=False)
        missing = [m for m in missing if not m.startswith("conditioner.backbone.")]
        if strict and (missing or unexpected):
            raise RuntimeError(f"missing={missing} unexpected={unexpected}")
        return missing, unexpected


def build_system(cfg: DictConfig, with_flow: bool, device="cpu") -> SafeHair:
    return SafeHair(cfg, build_template(cfg.template), with_flow=with_flow).to(device)


def load_system(ckpt_path: str, device="cpu", with_flow: Optional[bool] = None, overrides: Optional[dict] = None):
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = OmegaConf.create(ck["cfg"])
    if overrides:
        cfg = OmegaConf.merge(cfg, OmegaConf.create(overrides))
    if with_flow is None:
        with_flow = ck.get("stage", "ae") != "ae"
    model = build_system(cfg, with_flow=with_flow, device=device)
    model.load_ckpt_state(ck.get("ema") or ck["model"])
    return model, cfg, ck


class EMA:
    def __init__(self, model: nn.Module, decay: float = 0.999, skip_prefix: Optional[str] = "conditioner.backbone."):
        self.decay = decay
        self.skip_prefix = skip_prefix
        self.shadow = {k: v.detach().clone() for k, v in model.state_dict().items() if not (skip_prefix and k.startswith(skip_prefix))}

    @torch.no_grad()
    def update(self, model: nn.Module):
        for k, v in model.state_dict().items():
            if k not in self.shadow:
                continue
            if v.dtype.is_floating_point:
                self.shadow[k].lerp_(v.detach(), 1 - self.decay)
            else:
                self.shadow[k].copy_(v)

    def state_dict(self):
        return self.shadow

    def load_state_dict(self, sd):
        for k, v in sd.items():
            if k in self.shadow:
                self.shadow[k].copy_(v)

    def copy_to(self, model: nn.Module):
        model.load_state_dict(self.shadow, strict=False)
