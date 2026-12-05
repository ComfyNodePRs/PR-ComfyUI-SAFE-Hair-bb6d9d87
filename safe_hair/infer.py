from __future__ import annotations

import argparse
import os
import time

import numpy as np
import torch
from omegaconf import OmegaConf
from PIL import Image

from .appearance import estimate_hair_colors, linear_to_srgb
from .curl import CurlBank, add_curls
from .export import export_asset
from .render.camera import Cameras, eval_cameras, make_cameras
from .render.strand_raster import render_portrait
from .system import load_system


def load_image(path: str, size: int) -> torch.Tensor:
    im = Image.open(path).convert("RGB")
    w, h = im.size
    s = min(w, h)
    im = im.crop(((w - s) // 2, (h - s) // 2, (w - s) // 2 + s, (h - s) // 2 + s)).resize((size, size), Image.BICUBIC)
    return torch.from_numpy(np.asarray(im).astype(np.float32) / 255.0).permute(2, 0, 1)


def find_camera(args, image_path: str):
    if not args.camera_json:
        return None
    if os.path.isdir(args.camera_json):
        p = os.path.join(args.camera_json, os.path.splitext(os.path.basename(image_path))[0] + ".json")
        return p if os.path.exists(p) else None
    return args.camera_json


def load_mask(args, image_path: str, size: int):
    if not args.hair_mask:
        return None
    p = args.hair_mask
    if os.path.isdir(p):
        p = os.path.join(p, os.path.splitext(os.path.basename(image_path))[0] + ".png")
        if not os.path.exists(p):
            return None
    return load_image(p, size)[0] > 0.5


def get_camera(args, rc, image_path: str, device) -> Cameras:
    size = int(rc.size)
    p = find_camera(args, image_path)
    if p is not None:
        return Cameras.from_json(p, size).to(device)
    return eval_cameras(rc, [args.yaw], [args.pitch], device=device)


@torch.no_grad()
def reconstruct(model, img: torch.Tensor, cam: Cameras, steps: int, cfg_scale: float, tau: float, seed: int):
    dev = model.latent_mean.device
    cond = model.conditioner(img[None].to(dev), cam)
    gen = torch.Generator(device=dev).manual_seed(seed)
    zn = model.sample_latent(cond, steps, cfg_scale, generator=gen)
    pred = model.decode(model.denormalize(zn))
    act = pred["occ"][0] > tau
    return dict(pts=pred["pts"][0][act], fol_idx=pred["fol_idx"][act], uv=model.decoder.fol_uv[act], occ=pred["occ"][0][act], desc=pred["desc"][0][act], active=act, latent=zn, vis=cond["vis"][0, 0])


def save_preview(model, pts: torch.Tensor, img: torch.Tensor, cam: Cameras, rc, out_prefix: str):
    dev = pts.device
    size = int(rc.size)
    hp, hn = model.template.surface_samples()
    hs = (hp.to(dev), hn.to(dev))
    panels = [(img.permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)]
    views = make_cameras([0.0, 90.0, 180.0, -90.0], [0.0] * 4, 15.0, 0.5, float(rc.head_height), size, tuple(rc.target), device=dev)
    for c in [cam[0]] + [views[i] for i in range(4)]:
        r = render_portrait(pts, c, hs)
        panels.append((r["image"].permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8))
    Image.fromarray(np.concatenate(panels, 1)).save(out_prefix + "_preview.jpg", quality=92)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--image", nargs="+", required=True)
    ap.add_argument("--out", required=True, help="output directory")
    ap.add_argument("--camera_json", default=None, help="camera file, or a directory with <image name>.json files")
    ap.add_argument("--yaw", type=float, default=0.0)
    ap.add_argument("--pitch", type=float, default=0.0)
    ap.add_argument("--template_cache", default=None, help="override template.cache stored in the checkpoint")
    ap.add_argument("--steps", type=int, default=None)
    ap.add_argument("--cfg_scale", type=float, default=None)
    ap.add_argument("--tau", type=float, default=None)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--frame", choices=["canonical", "source"], default="canonical", help="'source' = frame/units of the template mesh (USC-HairSalon: metres)")
    ap.add_argument("--formats", default="npz,ply,obj,hair,data")
    ap.add_argument("--no_preview", action="store_true")
    ap.add_argument("--curl_gain", type=float, default=None, help="curl synthesis strength (default infer.curl_gain; 0 = off)")
    ap.add_argument("--curl_bank", default=None, help="default infer.curl_bank")
    ap.add_argument("--no_color", action="store_true", help="skip the hair colour estimate from the input image")
    ap.add_argument("--hair_mask", default=None, help="optional hair mask file, or directory of <image name>.png, for the colour estimate")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    overrides = {"template": {"cache": args.template_cache}} if args.template_cache else None
    model, cfg, _ = load_system(args.ckpt, device=device, with_flow=True, overrides=overrides)
    model.eval()
    steps = args.steps or int(cfg.infer.steps)
    cfg_scale = args.cfg_scale if args.cfg_scale is not None else float(cfg.infer.cfg_scale)
    tau = args.tau if args.tau is not None else float(cfg.infer.tau_occ)
    seed = args.seed if args.seed is not None else int(cfg.infer.seed)
    rc = cfg.render
    curl_gain = args.curl_gain if args.curl_gain is not None else float(OmegaConf.select(cfg, "infer.curl_gain", default=1.3))
    bank = None
    if curl_gain > 0:
        bank_path = args.curl_bank or OmegaConf.select(cfg, "infer.curl_bank", default="checkpoints/curl_bank.npz")
        if os.path.exists(bank_path):
            bank = CurlBank.load(bank_path).to(device)
        else:
            print(f"curl bank {bank_path} not found; curl synthesis disabled (build it with scripts/build_curl_bank.py)")
    os.makedirs(args.out, exist_ok=True)

    for path in args.image:
        name = os.path.splitext(os.path.basename(path))[0]
        img = load_image(path, int(rc.size))
        cam = get_camera(args, rc, path, device)
        t0 = time.time()
        rec = reconstruct(model, img, cam, steps, cfg_scale, tau, seed)
        if bank is not None:
            rec["pts"] = add_curls(rec["pts"], rec["desc"][:, 1], bank, gain=curl_gain, head=model.template, generator=torch.Generator(device=device).manual_seed(seed))
        if device.type == "cuda":
            torch.cuda.synchronize()
        dt = time.time() - t0
        prefix = os.path.join(args.out, name)
        pts = rec["pts"]
        meta = dict(source_image=path, steps=steps, cfg_scale=cfg_scale, tau_occ=tau, seed=seed, curl_gain=curl_gain if bank is not None else 0.0, inference_seconds=dt)
        colors = None
        if not args.no_color:
            app = estimate_hair_colors(rec["pts"], img, cam, model.template.surface_samples(), hair_mask=load_mask(args, path, int(rc.size)))
            colors = app["colors"]
            srgb = (linear_to_srgb(app["color"]) * 255).round().int().tolist()
            meta.update(hair_color_linear=app["color"].tolist(), hair_color_srgb="".join(f"{c:02x}" for c in srgb))
        if args.frame == "source":
            pts = torch.as_tensor(model.template.from_canonical(pts.reshape(-1, 3).cpu().numpy())).reshape(pts.shape)
            meta.update(units="template source units", frame="template mesh frame")
        files = export_asset(prefix, pts, rec["fol_idx"], rec["uv"], rec["occ"], rec["desc"], int(cfg.infer.n_guides), float(cfg.infer.guide_alpha), float(cfg.infer.guide_beta), formats=args.formats.split(","), meta=meta, colors=colors)
        if not args.no_preview:
            save_preview(model, rec["pts"], img, cam, rc, prefix)
        print(f"{name}: {int(rec['active'].sum())} strands in {dt:.2f}s -> {files.get('npz', prefix)}")


if __name__ == "__main__":
    main()
