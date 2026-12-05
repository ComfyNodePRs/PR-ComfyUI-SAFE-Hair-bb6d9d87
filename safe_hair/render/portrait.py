from __future__ import annotations

from typing import Dict, Optional

import torch

from ..scalp.template import HeadTemplate
from .camera import Cameras, random_cameras
from .strand_raster import render_portrait, sample_appearance


@torch.no_grad()
def synthesize_batch(template: HeadTemplate, occ: torch.Tensor, pts: torch.Tensor, rc, generator: Optional[torch.Generator] = None, cams: Optional[Cameras] = None, appearance_aug: Optional[bool] = None) -> Dict[str, torch.Tensor]:
    with torch.autocast(device_type=pts.device.type, enabled=False):
        B = occ.shape[0]
        dev = pts.device
        if cams is None:
            cams = random_cameras(B, rc, device=dev, generator=generator)
        hp, hn = template.surface_samples()
        hp, hn = hp.to(dev), hn.to(dev)
        aug = bool(rc.appearance_aug) if appearance_aug is None else appearance_aug
        out = {k: [] for k in ("image", "mask", "orient", "head_depth")}
        for b in range(B):
            app = sample_appearance(generator, aug)
            r = render_portrait(pts[b][occ[b]].float(), cams[b], (hp, hn), app, max_strands=int(rc.max_strands), generator=generator)
            for k in out:
                out[k].append(r[k])
        res = {k: torch.stack(v) for k, v in out.items()}
        res["cams"] = cams
        return res
