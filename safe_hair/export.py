from __future__ import annotations

import json
import os
from typing import Dict, Iterable, Optional

import numpy as np
import torch

from .data.canonicalize import LENGTH_SCALE, curl_descriptor, strand_params
from .data.strand_io import write_usc_data, write_yuksel_hair


def strand_features(pts: torch.Tensor) -> torch.Tensor:
    L, _, d = strand_params(pts)
    mean_dir = d.mean(-2)
    mean_dir = mean_dir / (mean_dir.norm(dim=-1, keepdim=True) + 1e-9)
    return torch.cat([(L / LENGTH_SCALE)[:, None], mean_dir, curl_descriptor(d)[:, None]], dim=-1)


def farthest_point_sampling(x: torch.Tensor, n: int, weights: Optional[torch.Tensor] = None, seed: int = 0) -> torch.Tensor:
    N = x.shape[0]
    n = min(n, N)
    g = torch.Generator().manual_seed(seed)
    idx = torch.empty(n, dtype=torch.long, device=x.device)
    idx[0] = torch.randint(N, (1,), generator=g).item()
    d = torch.full((N,), float("inf"), device=x.device)
    w = weights if weights is not None else torch.ones(N, device=x.device)
    for i in range(1, n):
        d = torch.minimum(d, ((x - x[idx[i - 1]]) ** 2).sum(-1))
        idx[i] = torch.argmax(d * w)
    return idx


def build_guide_families(uv: torch.Tensor, feat: torch.Tensor, n_guides: int = 512, alpha: float = 1.0, beta: float = 0.5, weights: Optional[torch.Tensor] = None) -> Dict[str, torch.Tensor]:
    if uv.shape[0] == 0:
        return dict(guides=torch.zeros(0, dtype=torch.long), assign=torch.zeros(0, dtype=torch.long))
    guides = farthest_point_sampling(uv, n_guides, weights)
    joint = torch.cat([uv * alpha**0.5, feat * beta**0.5], dim=-1)
    d = torch.cdist(joint, joint[guides])
    assign = d.argmin(dim=1)
    return dict(guides=guides, assign=assign)


def write_ply_polylines(path: str, pts: np.ndarray):
    N, T, _ = pts.shape
    V = pts.reshape(-1, 3)
    i = np.arange(N * T).reshape(N, T)
    E = np.stack([i[:, :-1].reshape(-1), i[:, 1:].reshape(-1)], 1)
    with open(path, "w") as f:
        f.write("ply\nformat ascii 1.0\n")
        f.write(f"element vertex {V.shape[0]}\nproperty float x\nproperty float y\nproperty float z\n")
        f.write(f"element edge {E.shape[0]}\nproperty int vertex1\nproperty int vertex2\nend_header\n")
        np.savetxt(f, V, fmt="%.4f")
        np.savetxt(f, E, fmt="%d")


def write_obj_curves(path: str, pts: np.ndarray):
    N, T, _ = pts.shape
    with open(path, "w") as f:
        f.write("# SAFE-Hair strands (mm)\n")
        for s in pts.reshape(-1, 3):
            f.write(f"v {s[0]:.4f} {s[1]:.4f} {s[2]:.4f}\n")
        for n in range(N):
            ids = " ".join(str(n * T + t + 1) for t in range(T))
            f.write(f"l {ids}\n")


def export_asset(
    out_prefix: str,
    pts: torch.Tensor,
    fol_idx: torch.Tensor,
    uv: torch.Tensor,
    occ_prob: Optional[torch.Tensor] = None,
    desc: Optional[torch.Tensor] = None,
    n_guides: int = 512,
    alpha: float = 1.0,
    beta: float = 0.5,
    formats: Iterable[str] = ("npz", "ply", "obj", "hair", "data"),
    meta: Optional[dict] = None,
    colors: Optional[torch.Tensor] = None,
) -> Dict[str, object]:
    os.makedirs(os.path.dirname(os.path.abspath(out_prefix)) or ".", exist_ok=True)
    pts = pts.detach().float().cpu()
    feat = strand_features(pts)
    fam = build_guide_families(uv.detach().float().cpu(), feat, n_guides, alpha, beta)
    P = pts.numpy().astype(np.float32)
    info = dict(
        n_strands=int(P.shape[0]),
        n_points=int(P.shape[1]),
        n_guides=int(fam["guides"].numel()),
        units="mm",
        frame="canonical template head (x right, y up, z front)",
        guide_alpha=alpha,
        guide_beta=beta,
        feature_layout="[L/100, mean_dir_xyz, curl]",
        descriptor_layout="[L/100, curl]",
    )
    if meta:
        info.update(meta)
    written = {}
    if "npz" in formats:
        p = out_prefix + ".npz"
        extra = {} if colors is None else dict(colors=colors.detach().float().cpu().numpy().astype(np.float16))
        if "hair_color_linear" in info:
            extra["hair_color"] = np.asarray(info["hair_color_linear"], np.float32)
        np.savez_compressed(
            p,
            **extra,
            points=P,
            follicle_id=fol_idx.cpu().numpy().astype(np.int32),
            uv=uv.cpu().numpy().astype(np.float32),
            occ_prob=(occ_prob.cpu().numpy().astype(np.float32) if occ_prob is not None else np.ones(P.shape[0], np.float32)),
            descriptor=(desc.detach().float().cpu().numpy() if desc is not None else np.zeros((P.shape[0], 0), np.float32)),
            features=feat.numpy().astype(np.float32),
            guide_strand_index=fam["guides"].numpy().astype(np.int32),
            guide_id=fam["assign"].numpy().astype(np.int32),
            meta=np.array(info, dtype=object),
        )
        written["npz"] = p
    if "ply" in formats:
        write_ply_polylines(out_prefix + ".ply", P)
        written["ply"] = out_prefix + ".ply"
    if "obj" in formats:
        write_obj_curves(out_prefix + ".obj", P)
        written["obj"] = out_prefix + ".obj"
    if "hair" in formats:
        write_yuksel_hair(out_prefix + ".hair", list(P))
        written["hair"] = out_prefix + ".hair"
    if "data" in formats:
        write_usc_data(out_prefix + ".data", list(P))
        written["data"] = out_prefix + ".data"
    with open(out_prefix + ".json", "w") as f:
        json.dump(dict(info, files=written, guide_strand_index=fam["guides"].tolist()), f, indent=1)
    written["json"] = out_prefix + ".json"
    return written


def validate_export(npz_path: str) -> bool:
    try:
        d = np.load(npz_path, allow_pickle=True)
        P = d["points"]
        ok = P.ndim == 3 and P.shape[0] > 0 and np.isfinite(P).all()
        ok &= d["follicle_id"].shape[0] == P.shape[0] and d["guide_id"].shape[0] == P.shape[0]
        return bool(ok)
    except Exception:
        return False
