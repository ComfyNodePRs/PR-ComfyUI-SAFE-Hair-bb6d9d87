from __future__ import annotations

import argparse
import json
import os
import time

import cv2
import numpy as np
import torch
import trimesh
from omegaconf import OmegaConf
from PIL import Image

from .appearance import estimate_hair_colors, linear_to_srgb
from .curl import CurlBank, add_curls
from .export import export_asset
from .infer import reconstruct
from .refine import Target, Torso, refine
from .render.camera import make_cameras
from .render.strand_raster import render_portrait
from .system import load_system
from .wild import PARSING_MODEL, Preprocessor, camera, reframe


def to_tensor(img: np.ndarray, size: int) -> torch.Tensor:
    if img.shape[0] != size:
        img = cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA)
    return torch.from_numpy(img.astype(np.float32) / 255.0).permute(2, 0, 1)


def preview(model, rc, photo, overlay, raw, pts, cam, out_path):
    dev = pts.device
    size = int(rc.size)
    hp, hn = model.template.surface_samples()
    hs = (hp.to(dev), hn.to(dev))
    views = make_cameras([0.0, 90.0, 180.0], [0.0] * 3, 15.0, 0.42, float(rc.head_height), size, (0.0, -60.0, 0.0), device=dev)

    def rend(p, c):
        return (render_portrait(p, c, hs)["image"].permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)

    ov = cv2.resize(overlay, (size, size), interpolation=cv2.INTER_NEAREST)
    row = [cv2.resize(photo, (size, size)), rend(raw, views[0]), ov, rend(pts, cam[0])] + [rend(pts, views[i]) for i in range(3)]
    im = np.concatenate(row, 1)
    Image.fromarray(cv2.resize(im, (im.shape[1] // 2, im.shape[0] // 2), interpolation=cv2.INTER_AREA)).save(out_path, quality=90)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--image", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--fill", type=float, default=0.5, help="max head height / image height of the network input")
    ap.add_argument("--no_refine", action="store_true")
    ap.add_argument("--iters", type=int, default=500)
    ap.add_argument("--curl_gain", type=float, default=None)
    ap.add_argument("--curl_bank", default=None)
    ap.add_argument("--formats", default="npz,ply,obj,hair,data")
    ap.add_argument("--save_raw", action="store_true", help="also export the network output before refinement")
    ap.add_argument("--no_preview", action="store_true")
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--parsing_model", default=PARSING_MODEL, help="Hugging Face id or local directory of the face parser")
    ap.add_argument("--landmarker", default=None, help="local face_landmarker.task (downloaded when omitted)")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, cfg, _ = load_system(args.ckpt, device=device, with_flow=True)
    model.eval()
    rc = cfg.render
    steps, cfg_scale, tau = int(cfg.infer.steps), float(cfg.infer.cfg_scale), float(cfg.infer.tau_occ)
    seed = args.seed if args.seed is not None else int(cfg.infer.seed)
    curl_gain = args.curl_gain if args.curl_gain is not None else float(OmegaConf.select(cfg, "infer.curl_gain", default=1.3))
    bank = None
    if curl_gain > 0:
        bank_path = args.curl_bank or OmegaConf.select(cfg, "infer.curl_bank", default="checkpoints/curl_bank.npz")
        if os.path.exists(bank_path):
            bank = CurlBank.load(bank_path).to(device)
        else:
            print(f"curl bank {bank_path} not found; curl synthesis disabled")
    head = model.template
    torso = Torso()
    bust = trimesh.util.concatenate([head.mesh, torso.mesh()])
    cache = getattr(head, "cache_path", None)
    pre = Preprocessor(head.mesh, os.path.splitext(cache)[0] + "_landmarks.npz" if cache else None, device=str(device),
                       parsing_model=args.parsing_model, landmarker_path=args.landmarker)
    os.makedirs(args.out, exist_ok=True)

    for path in args.image:
        name = os.path.splitext(os.path.basename(path))[0]
        prefix = os.path.join(args.out, name)
        t0 = time.time()
        p = pre(path)
        img_in, cam_in_d, (mask_in,) = reframe(p["img"], p["cam"], [p["cues"].hair], fill=args.fill, head_height=float(rc.head_height))
        Image.fromarray(img_in).save(prefix + "_input.png")
        json.dump(cam_in_d, open(prefix + "_camera.json", "w"), indent=1)
        cam_in = camera(cam_in_d).to(device)
        if cam_in.size != int(rc.size):
            cam_in.K[:, :2] *= int(rc.size) / cam_in.size
            cam_in.size = int(rc.size)
        x = to_tensor(img_in, int(rc.size))
        rec = reconstruct(model, x, cam_in, steps, cfg_scale, tau, seed)
        if bank is not None:
            rec["pts"] = add_curls(rec["pts"], rec["desc"][:, 1], bank, gain=curl_gain, head=head, generator=torch.Generator(device=device).manual_seed(seed))
        raw = rec["pts"]
        mask_t = torch.from_numpy(cv2.resize(mask_in.astype(np.float32), (int(rc.size),) * 2, interpolation=cv2.INTER_AREA) > 0.5)
        meta = dict(source_image=path, steps=steps, seed=seed, curl_gain=curl_gain if bank is not None else 0.0, camera_fit_px=p["cam"]["err"])
        common = (rec["fol_idx"], rec["uv"], rec["occ"], rec["desc"], int(cfg.infer.n_guides), float(cfg.infer.guide_alpha), float(cfg.infer.guide_beta))
        if args.save_raw or args.no_refine:
            app = estimate_hair_colors(raw, x, cam_in, head.surface_samples(), hair_mask=mask_t)
            export_asset(prefix + ("" if args.no_refine else "_raw"), raw, *common, formats=args.formats.split(","), meta=meta, colors=app["colors"])
        if args.no_refine:
            print(f"{name}: {raw.shape[0]} strands (no refinement) in {time.time() - t0:.1f}s")
            continue
        tg = Target(p["cues"], camera(p["cam"]), p["cam"]["head_scale"], bust, device=device)
        Q, info = refine(raw.cpu().numpy(), tg, head, torso, pre.chin_y, iters=args.iters, seed=seed)
        pts = torch.from_numpy(Q).to(device)
        app = estimate_hair_colors(pts, x, cam_in, head.surface_samples(), hair_mask=mask_t)
        srgb = (linear_to_srgb(app["color"]) * 255).round().int().tolist()
        meta.update(hair_color_linear=app["color"].tolist(), hair_color_srgb="".join(f"{c:02x}" for c in srgb),
                    refine=dict(iou_before=info["iou_before"], iou_after=info["iou_after"], floor=info["floor"], grow_to=info["grow_to"]))
        files = export_asset(prefix, pts, *common, formats=args.formats.split(","), meta=meta, colors=app["colors"])
        if not args.no_preview:
            t = tg.hair.cpu().numpy()
            m = info["mask"]
            ov = (np.stack([m & ~t, m & t, t & ~m], -1) * 255).astype(np.uint8)
            preview(model, rc, p["img"], ov, raw, pts, cam_in, prefix + "_preview.jpg")
        print(f"{name}: {pts.shape[0]} strands, silhouette IoU {info['iou_before']:.3f} -> {info['iou_after']:.3f}, "
              f"floor {info['floor']}, grow to {info['grow_to']}, {time.time() - t0:.1f}s -> {files.get('npz', prefix)}")
    pre.landmarker.close()


if __name__ == "__main__":
    main()
