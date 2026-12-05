from __future__ import annotations

import glob
import os
from typing import Dict, List, Optional

import numpy as np
import torch
from torch.utils.data import Dataset

from ..scalp.template import HeadTemplate
from .canonicalize import assign_follicles


def save_hairstyle(path: str, prep: Dict[str, object], meta: Optional[dict] = None):
    np.savez_compressed(
        path,
        strands=prep["strands"].numpy().astype(np.float16),
        empty=prep["empty"].numpy().astype(np.float16),
        meta=np.array(meta or {}, dtype=object),
    )


def load_hairstyle(path: str):
    d = np.load(path, allow_pickle=True)
    meta = d["meta"].item() if "meta" in d else {}
    return d["strands"].astype(np.float32), d["empty"].astype(np.float32), meta


def list_split(root: str, split: str, split_file: Optional[str] = None) -> List[str]:
    if split_file:
        with open(split_file) as f:
            names = [l.strip() for l in f if l.strip()]
        return [os.path.join(root, n if n.endswith(".npz") else n + ".npz") for n in names]
    files = sorted(glob.glob(os.path.join(root, split, "**", "*.npz"), recursive=True))
    if not files:
        raise FileNotFoundError(f"no hairstyle .npz under {os.path.join(root, split)}")
    return files


class HairDataset(Dataset):
    def __init__(self, root: str, template: HeadTemplate, split: str = "train", mirror_aug: bool = False, split_file: Optional[str] = None, files: Optional[List[str]] = None, max_dist_factor: float = 2.5, return_gt: bool = False):
        self.files = files if files is not None else list_split(root, split, split_file)
        self.root = root
        fol = template.follicles
        self.fol_pos = fol.pos.numpy()
        self.mirror_aug = mirror_aug
        self.max_dist_factor = max_dist_factor
        self.return_gt = return_gt
        self.categories = [self._category(f) for f in self.files]

    def _category(self, path: str) -> str:
        rel = os.path.relpath(path, self.root).split(os.sep)
        return rel[1] if len(rel) > 2 else "default"

    def sample_weights(self, power: float = 0.5) -> torch.Tensor:
        _, inv = np.unique(self.categories, return_inverse=True)
        cnt = np.bincount(inv).astype(np.float64)
        return torch.as_tensor(cnt[inv] ** -power)

    def __len__(self):
        return len(self.files)

    def __getitem__(self, i: int):
        strands, empty, meta = load_hairstyle(self.files[i])
        mirrored = bool(self.mirror_aug and np.random.rand() < 0.5)
        if mirrored:
            strands = strands * np.array([-1, 1, 1], np.float32)
            empty = empty * np.array([-1, 1, 1], np.float32)
        occ, src = assign_follicles(self.fol_pos, strands, empty, self.max_dist_factor)
        item = dict(
            occ=torch.as_tensor(occ),
            src=torch.as_tensor(src, dtype=torch.long).clamp_min(0),
            strands=torch.as_tensor(strands).half(),
            name=os.path.splitext(os.path.relpath(self.files[i], self.root))[0],
            category=self.categories[i],
            mirrored=mirrored,
        )
        if self.return_gt:
            item["gt"] = torch.as_tensor(strands)
        return item



def collate(batch: List[dict]) -> dict:
    n = max(b["strands"].shape[0] for b in batch)
    T = batch[0]["strands"].shape[1]
    strands = torch.zeros(len(batch), max(n, 1), T, 3, dtype=torch.float16)
    for i, b in enumerate(batch):
        strands[i, : b["strands"].shape[0]] = b["strands"]
    out = dict(
        occ=torch.stack([b["occ"] for b in batch]),
        src=torch.stack([b["src"] for b in batch]),
        strands=strands,
        name=[b["name"] for b in batch],
        category=[b["category"] for b in batch],
        mirrored=torch.tensor([b["mirrored"] for b in batch]),
    )
    if "gt" in batch[0]:
        out["gt"] = [b["gt"] for b in batch]
    return out


def dense_follicle_strands(batch: dict, fol_pos: torch.Tensor, device) -> tuple:
    occ = batch["occ"].to(device, non_blocking=True)
    src = batch["src"].to(device, non_blocking=True)
    s = batch["strands"].to(device, non_blocking=True).float()
    B, R = src.shape
    T = s.shape[2]
    g = torch.gather(s, 1, src[..., None, None].expand(B, R, T, 3))
    pts = (g - g[:, :, :1] + fol_pos.to(device)[None, :, None]) * occ[..., None, None]
    return occ, pts


