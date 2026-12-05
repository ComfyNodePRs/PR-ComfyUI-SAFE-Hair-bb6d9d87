"""SAFE-Hair pipeline pieces used by the nodes: model files, loading, preprocessing, sampling and previews."""
from __future__ import annotations

import atexit
import logging
import os
import shutil
import threading
import time
import urllib.request
import zipfile
from dataclasses import dataclass, field

import cv2
import numpy as np
import torch
import trimesh
from omegaconf import OmegaConf

from .safe_hair.appearance import estimate_hair_colors, linear_to_srgb
from .safe_hair.curl import CurlBank, add_curls
from .safe_hair.infer import reconstruct
from .safe_hair.models import conditioning
from .safe_hair.refine import Target, Torso, refine
from .safe_hair.render.camera import make_cameras
from .safe_hair.render.strand_raster import render_portrait
from .safe_hair.system import load_system
from .safe_hair.wild import (FaceParser, Landmarker, LANDMARKER_URL, PARSING_MODEL, camera, fit_camera, gabor_orientation,
                             parse_masks, reframe, template_landmarks)
from .safe_hair.refine import Cues

log = logging.getLogger("SAFE-Hair")

HF_REPO = "WANGAndyYucheng/SAFE-Hair"
CHECKPOINTS = ["safehair_hair20k.pt"]
CURL_BANK = "curl_bank.npz"
TEMPLATE = "usc_template.npz"
# USC-HairSalon (Hu et al. 2015), linked from the author's page https://huliwenkidkid.github.io/liwenhu.github.io/
USC_URL = "https://www.dropbox.com/s/gsutznb4z58hm93/hairstyles.zip?dl=1"
CHEEKS = (234, 454)  # MediaPipe face-oval landmarks at the widest points of the face


# --------------------------------------------------------------------------- model files

def _download(url: str, dst: str):
    tmp = dst + ".part"
    log.info("SAFE-Hair: downloading %s -> %s", url, dst)
    with urllib.request.urlopen(url) as r, open(tmp, "wb") as f:
        shutil.copyfileobj(r, f, length=1 << 22)
    os.replace(tmp, dst)


def ensure_hf_file(model_dir: str, name: str) -> str:
    path = os.path.join(model_dir, name)
    if not os.path.exists(path):
        from huggingface_hub import hf_hub_download
        log.info("SAFE-Hair: downloading %s from %s", name, HF_REPO)
        hf_hub_download(HF_REPO, name, local_dir=model_dir)
    return path


def ensure_face_parser(model_dir: str) -> str:
    path = os.path.join(model_dir, "face-parsing")
    if not os.path.exists(os.path.join(path, "config.json")):
        from huggingface_hub import snapshot_download
        log.info("SAFE-Hair: downloading face parser %s", PARSING_MODEL)
        snapshot_download(PARSING_MODEL, local_dir=path, allow_patterns=["*.json", "*.safetensors"])
    return path


def ensure_landmarker(model_dir: str) -> str:
    path = os.path.join(model_dir, "face_landmarker.task")
    if not os.path.exists(path):
        _download(LANDMARKER_URL, path)
    return path


def ensure_template(model_dir: str) -> str:
    """The template is built from the USC-HairSalon head, which cannot be redistributed: download and build it once."""
    path = os.path.join(model_dir, TEMPLATE)
    if os.path.exists(path):
        return path
    from .template_builder import build_template_file
    usc = os.path.join(model_dir, "usc_hairsalon")
    data = os.path.join(usc, "hairstyles")
    if not os.path.exists(os.path.join(data, "head_model.obj")):
        os.makedirs(usc, exist_ok=True)
        zp = os.path.join(usc, "hairstyles.zip")
        if not os.path.exists(zp):
            log.info("SAFE-Hair: %s is missing; downloading USC-HairSalon (3.5 GB) to build it", TEMPLATE)
            _download(USC_URL, zp)
        with zipfile.ZipFile(zp) as z:
            members = [m for m in z.namelist() if m.startswith("hairstyles/") and m.endswith((".obj", ".data"))]
            z.extractall(usc, members)
        os.remove(zp)
    log.info("SAFE-Hair: building %s (a few minutes, once)", path)
    build_template_file(os.path.join(data, "head_model.obj"), data, path, log=lambda m: log.info("SAFE-Hair: %s", m))
    shutil.rmtree(usc, ignore_errors=True)  # 3.8 GB of hairstyles are only needed for the build
    return path


# DINOv2 backbones: (architecture in the bundled dinov2 code, register tokens, ffn layer). SAFE-Hair loads DINOv2 through
# torch.hub, which needs github.com at load time even with the weights at hand; the bundled code avoids that, and the
# backbone weights come from the SAFE-Hair checkpoint (the released one stores the whole fine-tuned backbone).
DINO_ARCHS = {
    "dinov2_vits14": ("vit_small", 0, "mlp"), "dinov2_vitb14": ("vit_base", 0, "mlp"),
    "dinov2_vitl14": ("vit_large", 0, "mlp"), "dinov2_vitg14": ("vit_giant2", 0, "swiglufused"),
    "dinov2_vits14_reg": ("vit_small", 4, "mlp"), "dinov2_vitb14_reg": ("vit_base", 4, "mlp"),
    "dinov2_vitl14_reg": ("vit_large", 4, "mlp"), "dinov2_vitg14_reg": ("vit_giant2", 4, "swiglufused"),
}
DINO_URL = "https://dl.fbaipublicfiles.com/dinov2/{base}/{name}_pretrain.pth"
_hub_load_dino = conditioning.load_dino


def load_dino_bundled(name: str):
    """Drop-in for safe_hair.models.conditioning.load_dino: same network, built from the bundled code, no weights."""
    if name not in DINO_ARCHS:
        return _hub_load_dino(name)  # 'none' (the small offline CNN) or an unknown name: original behaviour
    from .dinov2.models import vision_transformer as vits
    arch, n_reg, ffn = DINO_ARCHS[name]
    model = vits.__dict__[arch](img_size=518, patch_size=14, init_values=1.0, ffn_layer=ffn, block_chunks=0,
                                num_register_tokens=n_reg, interpolate_antialias=False, interpolate_offset=0.1)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model, model.embed_dim


conditioning.load_dino = load_dino_bundled  # only affects this package's copy of safe_hair


def ensure_backbone_weights(model, ck: dict, model_dir: str):
    """A checkpoint trained with a frozen backbone does not store it: load the public DINOv2 weights, then the checkpoint."""
    name = str(OmegaConf.select(OmegaConf.create(ck["cfg"]), "model.flow.dino", default="none"))
    if name not in DINO_ARCHS or model.conditioner is None:
        return
    sd = ck.get("ema") or ck["model"]
    if all(f"conditioner.backbone.{k}" in sd for k in model.conditioner.backbone.state_dict()):
        return
    base = name.removesuffix("_reg")
    url = DINO_URL.format(base=base, name=name.replace("_reg", "_reg4"))
    log.info("SAFE-Hair: the checkpoint has no DINOv2 weights; downloading %s", url)
    weights = torch.hub.load_state_dict_from_url(url, model_dir=os.path.join(model_dir, "dinov2"), map_location="cpu")
    model.conditioner.backbone.load_state_dict(weights, strict=True)
    model.load_ckpt_state(sd)  # the fine-tuned blocks, if any, on top


# --------------------------------------------------------------------------- loaded model

@dataclass
class SafeHairModel:
    model: torch.nn.Module
    cfg: object
    bank: CurlBank | None
    parser: FaceParser
    landmarker: Landmarker
    lm3d: np.ndarray
    lm_ok: np.ndarray
    torso: Torso
    bust: trimesh.Trimesh
    name: str
    device: torch.device = field(default_factory=lambda: torch.device("cpu"))

    @property
    def head(self):
        return self.model.template

    @property
    def size(self) -> int:
        return int(self.cfg.render.size)

    @property
    def chin_y(self) -> float:
        return float(self.lm3d[152, 1])

    def to(self, device) -> "SafeHairModel":
        device = torch.device(device)
        if device != self.device:
            self.model.to(device)
            self.parser.net.to(device)
            self.parser.device = device
            if self.bank is not None:
                self.bank = self.bank.to(device)
            self.device = device
        return self


def _close_at_exit(landmarker: Landmarker):
    """Close the MediaPipe landmarker before Python stops the thread pools it closes through: left to its __del__, or to
    atexit (which runs after those pools are shut down), closing fails with a traceback at exit."""
    def close():
        try:
            landmarker.close()
        except Exception:  # noqa: BLE001 - shutting down anyway
            pass
    try:
        threading._register_atexit(close)  # runs before concurrent.futures shuts its executors down
    except Exception:  # noqa: BLE001 - private API; fall back to the regular hook
        atexit.register(close)


def load_model(model_dir: str, ckpt_name: str, device) -> SafeHairModel:
    ckpt = ensure_hf_file(model_dir, ckpt_name)
    bank_path = ensure_hf_file(model_dir, CURL_BANK)
    template = ensure_template(model_dir)
    parser_dir = ensure_face_parser(model_dir)
    lm_path = ensure_landmarker(model_dir)
    model, cfg, ck = load_system(ckpt, device="cpu", with_flow=True, overrides={"template": {"cache": template}})
    ensure_backbone_weights(model, ck, model_dir)
    del ck
    model.eval()
    bank = CurlBank.load(bank_path)
    parser = FaceParser("cpu", parser_dir)
    landmarker = Landmarker(lm_path)
    _close_at_exit(landmarker)
    head = model.template
    lm3d, ok = template_landmarks(head.mesh, landmarker, os.path.splitext(template)[0] + "_landmarks.npz", int(cfg.render.size))
    torso = Torso()
    bust = trimesh.util.concatenate([head.mesh, torso.mesh()])
    return SafeHairModel(model, cfg, bank, parser, landmarker, lm3d, ok, torso, bust, ckpt_name).to(device)


# --------------------------------------------------------------------------- preprocessing

def square_image(im: np.ndarray, size: int) -> np.ndarray:
    """Same as safe_hair.wild.load_square, from an RGB uint8 array: pad to a square with the background colour."""
    im = im.astype(np.float32)
    h, w = im.shape[:2]
    rows = np.nonzero(im.mean((1, 2)) > 8)[0]
    cols = np.nonzero(im.mean((0, 2)) > 8)[0]
    if len(rows) < 2 or len(cols) < 2:
        rows, cols = np.arange(h), np.arange(w)
    a = np.zeros((h, w), np.float32)
    a[rows[0]:rows[-1] + 1, cols[0]:cols[-1] + 1] = 1
    sub = im[rows[0]:rows[-1] + 1, cols[0]:cols[-1] + 1]
    bg = np.median(np.concatenate([sub[0], sub[-1], sub[:, 0], sub[:, -1]]), 0)
    s = max(h, w)
    canvas = np.empty((s, s, 3), np.float32)
    canvas[:] = bg
    r = max(2, int(0.01 * s))
    a = cv2.erode(a, np.ones((3, 3)), borderType=cv2.BORDER_CONSTANT, borderValue=0, iterations=r)
    a = cv2.GaussianBlur(a, (0, 0), r)[..., None]
    y0, x0 = (s - h) // 2, (s - w) // 2
    canvas[y0:y0 + h, x0:x0 + w] = a * im + (1 - a) * bg
    return cv2.resize(canvas, (size, size), interpolation=cv2.INTER_AREA).clip(0, 255).astype(np.uint8)


def _detect(landmarker: Landmarker, im: np.ndarray, x0: int, y0: int, side: int, size: int = 512):
    """Run the landmarker on the square window (x0, y0, side) of im; landmarks in image coordinates or None."""
    h, w = im.shape[:2]
    win = np.zeros((side, side, 3), np.uint8)
    xa, ya, xb, yb = max(x0, 0), max(y0, 0), min(x0 + side, w), min(y0 + side, h)
    if xb <= xa or yb <= ya:
        return None
    win[ya - y0:yb - y0, xa - x0:xb - x0] = im[ya:yb, xa:xb]
    lm = landmarker(cv2.resize(win, (size, size), interpolation=cv2.INTER_AREA if side > size else cv2.INTER_CUBIC))
    if lm is None:
        return None
    lm = lm.copy()
    lm[:, :2] = lm[:, :2] * side / size + np.array([x0, y0])
    return lm


def find_face(landmarker: Landmarker, im: np.ndarray):
    """Face landmarks in image coordinates: the whole image first, then windows of shrinking size (small faces)."""
    h, w = im.shape[:2]
    s = max(h, w)
    lm = _detect(landmarker, im, (w - s) // 2, (h - s) // 2, s)
    if lm is not None:
        return lm
    short = min(h, w)
    for frac in (0.6, 0.4, 0.27, 0.18):
        side = max(64, int(short * frac))
        step = side // 2
        for y in range(0, max(h - side, 0) + step, step):      # top first: heads are usually high in the frame
            for x in range(0, max(w - side, 0) + step, step):
                lm = _detect(landmarker, im, min(x, max(w - side, 0)), min(y, max(h - side, 0)), side)
                if lm is not None:
                    return lm
    return None


def portrait_crop(im: np.ndarray, lm: np.ndarray, crop_scale: float, head_y: float = 0.45):
    """Square crop of side crop_scale x face width around the face, padded with the image's background colour."""
    h, w = im.shape[:2]
    fw = float(np.linalg.norm(lm[CHEEKS[0], :2] - lm[CHEEKS[1], :2]))
    cx, cy = lm[:, 0].mean(), lm[:, 1].mean()
    side = int(round(crop_scale * fw))
    x0, y0 = int(round(cx - side / 2)), int(round(cy - head_y * side))
    bg = np.median(np.concatenate([im[0], im[-1], im[:, 0], im[:, -1]]), 0).astype(np.uint8)
    out = np.empty((side, side, 3), np.uint8)
    out[:] = bg
    xa, ya, xb, yb = max(x0, 0), max(y0, 0), min(x0 + side, w), min(y0 + side, h)
    out[ya - y0:yb - y0, xa - x0:xb - x0] = im[ya:yb, xa:xb]
    return out, (x0, y0, side)


def preprocess(m: SafeHairModel, image: np.ndarray, framing: str = "auto", crop_scale: float = 4.0, fill: float = 0.5):
    """RGB uint8 image -> network input, camera and cues (safe_hair.wild.Preprocessor + reframing, from an array)."""
    crop = None
    if framing != "full image":
        lm = find_face(m.landmarker, image)
        if lm is None:
            raise RuntimeError("SAFE-Hair: no face found in the image")
        fw = float(np.linalg.norm(lm[CHEEKS[0], :2] - lm[CHEEKS[1], :2]))
        # crop when asked to, or when the face is small in the frame (full-body or wide shots)
        if framing == "portrait crop" or max(image.shape[:2]) > 1.25 * crop_scale * fw:
            image, crop = portrait_crop(image, lm, crop_scale)
    img = square_image(image, m.size)
    lm = m.landmarker(img)
    if lm is None:
        raise RuntimeError("SAFE-Hair: no face found after framing; try framing='portrait crop' or another crop_scale")
    with torch.no_grad():
        hair, face, body = parse_masks(m.parser(img))
    theta, conf = gabor_orientation(img, hair)
    cam = fit_camera(lm, m.lm3d, m.lm_ok, m.size)
    img_in, cam_in, (mask_in,) = reframe(img, cam, [hair], fill=fill, head_height=float(m.cfg.render.head_height))
    return dict(img=img, cues=Cues(hair, face, body, theta, conf), cam=cam, landmarks=lm, img_in=img_in, cam_in=cam_in,
                mask_in=mask_in, crop=crop)


# --------------------------------------------------------------------------- sampling

def _to_tensor(img: np.ndarray, size: int) -> torch.Tensor:
    if img.shape[0] != size:
        img = cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA)
    return torch.from_numpy(img.astype(np.float32) / 255.0).permute(2, 0, 1)


def sample(m: SafeHairModel, p: dict, seed: int = 0, curl_gain: float = 1.3, refine_strands: bool = True, iters: int = 500,
           interrupt=None):
    """Network reconstruction, curl synthesis, test-time refinement and hair colours, as safe_hair.infer_wild."""
    cfg, dev, head, size = m.cfg, m.device, m.head, m.size
    t0 = time.time()
    cam_in = camera(p["cam_in"]).to(dev)
    if cam_in.size != size:
        cam_in.K[:, :2] *= size / cam_in.size
        cam_in.size = size
    x = _to_tensor(p["img_in"], size)
    rec = reconstruct(m.model, x, cam_in, int(cfg.infer.steps), float(cfg.infer.cfg_scale), float(cfg.infer.tau_occ), seed)
    if m.bank is not None and curl_gain > 0:
        rec["pts"] = add_curls(rec["pts"], rec["desc"][:, 1], m.bank, gain=curl_gain, head=head,
                               generator=torch.Generator(device=dev).manual_seed(seed))
    raw = rec["pts"]
    mask_t = torch.from_numpy(cv2.resize(p["mask_in"].astype(np.float32), (size, size), interpolation=cv2.INTER_AREA) > 0.5)
    meta = dict(seed=seed, curl_gain=curl_gain if m.bank is not None else 0.0, camera_fit_px=p["cam"]["err"], checkpoint=m.name)
    if interrupt:
        interrupt()
    info, pts = None, raw
    if refine_strands:
        tg = Target(p["cues"], camera(p["cam"]), p["cam"]["head_scale"], m.bust, device=dev)
        Q, info = refine(raw.cpu().numpy(), tg, head, m.torso, m.chin_y, iters=iters, seed=seed)
        info["target"] = tg.hair.cpu().numpy().astype(bool)
        pts = torch.from_numpy(Q).to(dev)
        meta["refine"] = dict(iou_before=info["iou_before"], iou_after=info["iou_after"], floor=info["floor"], grow_to=info["grow_to"])
    app = estimate_hair_colors(pts, x, cam_in, head.surface_samples(), hair_mask=mask_t)
    srgb = (linear_to_srgb(app["color"]) * 255).round().int().tolist()
    meta.update(hair_color_linear=app["color"].tolist(), hair_color_srgb="".join(f"{c:02x}" for c in srgb),
                seconds=round(time.time() - t0, 1))
    return dict(pts=pts, raw=raw, colors=app["colors"], fol_idx=rec["fol_idx"], uv=rec["uv"], occ=rec["occ"], desc=rec["desc"],
                meta=meta, info=info, cam_in=cam_in, cfg_infer=OmegaConf.to_container(cfg.infer))


def preview(m: SafeHairModel, p: dict, s: dict) -> np.ndarray:
    """Input, network output, mask overlap (red: extra, green: match, blue: missing), result from the input camera
    and front / side / back views, as the infer_wild preview."""
    size, dev = m.size, m.device
    hp, hn = m.head.surface_samples()
    hs = (hp.to(dev), hn.to(dev))
    views = make_cameras([0.0, 90.0, 180.0], [0.0] * 3, 15.0, 0.42, float(m.cfg.render.head_height), size, (0.0, -60.0, 0.0), device=dev)

    def rend(pts, c):
        return (render_portrait(pts, c, hs)["image"].permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)

    panels = [cv2.resize(p["img"], (size, size)), rend(s["raw"], views[0])]
    if s["info"] is not None:
        t, mk = s["info"]["target"], np.asarray(s["info"]["mask"], bool)
        ov = (np.stack([mk & ~t, mk & t, t & ~mk], -1) * 255).astype(np.uint8)
        panels.append(cv2.resize(ov, (size, size), interpolation=cv2.INTER_NEAREST))
    panels += [rend(s["pts"], s["cam_in"][0])] + [rend(s["pts"], views[i]) for i in range(3)]
    return np.concatenate(panels, 1)
