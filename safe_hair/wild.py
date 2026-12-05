from __future__ import annotations

import os
import urllib.request

import cv2
import numpy as np
import torch
import trimesh
from PIL import Image

from .render.camera import Cameras, make_cameras
from .refine import Cues

PARSING_MODEL = "jonathandinu/face-parsing"
LANDMARKER_URL = "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task"
CACHE = os.path.join(os.path.expanduser(os.environ.get("XDG_CACHE_HOME", "~/.cache")), "safe_hair")
HAIR_LABELS = (13, 14)
FACE_LABELS = (1, 2, 3, 4, 5, 6, 7, 10, 11, 12)
CHIN = 152
UPPER_OVAL = [10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 93, 234, 127, 162, 21, 54, 103, 67, 109]
EYES = [33, 133, 160, 159, 158, 144, 145, 153, 362, 263, 387, 386, 385, 373, 374, 380]
BROWS = [70, 63, 105, 66, 107, 336, 296, 334, 293, 300]
NOSE = [1, 2, 4, 5, 6, 168, 197, 195, 98, 327, 129, 358, 64, 294]
STABLE = UPPER_OVAL + EYES + BROWS + NOSE


def load_square(path: str, size: int = 512) -> np.ndarray:
    im = np.asarray(Image.open(path).convert("RGB")).astype(np.float32)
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


class FaceParser:
    def __init__(self, device="cuda", model=PARSING_MODEL):
        from transformers import SegformerForSemanticSegmentation, SegformerImageProcessor
        self.proc = SegformerImageProcessor.from_pretrained(model)
        self.net = SegformerForSemanticSegmentation.from_pretrained(model).to(device).eval()
        self.device = device

    @torch.no_grad()
    def __call__(self, img: np.ndarray) -> np.ndarray:
        x = self.proc(images=Image.fromarray(img), return_tensors="pt")["pixel_values"].to(self.device)
        lg = self.net(pixel_values=x).logits
        lg = torch.nn.functional.interpolate(lg, size=img.shape[:2], mode="bilinear", align_corners=False)
        return lg.softmax(1)[0].cpu().numpy()


class Landmarker:
    def __init__(self, path: str | None = None):
        import mediapipe as mp
        from mediapipe.tasks import python as mpp
        from mediapipe.tasks.python import vision
        if path is None:
            path = os.path.join(CACHE, "face_landmarker.task")
            if not os.path.exists(path):
                os.makedirs(CACHE, exist_ok=True)
                urllib.request.urlretrieve(LANDMARKER_URL, path)
        opts = vision.FaceLandmarkerOptions(base_options=mpp.BaseOptions(model_asset_path=path), num_faces=1)
        self.det = vision.FaceLandmarker.create_from_options(opts)
        self.mp = mp

    def close(self):
        if self.det is not None:
            self.det.close()
            self.det = None

    def __call__(self, img: np.ndarray):
        h, w = img.shape[:2]
        r = self.det.detect(self.mp.Image(image_format=self.mp.ImageFormat.SRGB, data=np.ascontiguousarray(img)))
        if not r.face_landmarks:
            return None
        return np.array([[p.x * w, p.y * h, p.z * w] for p in r.face_landmarks[0]], np.float32)


def parse_masks(prob: np.ndarray, min_area: int = 150):
    lab = prob.argmax(0)
    hair = (sum(prob[i] for i in HAIR_LABELS) > 0.5).astype(np.uint8)
    n, cc, stats, _ = cv2.connectedComponentsWithStats(hair)
    keep = np.zeros(hair.shape, np.float32)
    for i in range(1, n):
        if stats[i, cv2.CC_STAT_AREA] > min_area:
            keep[cc == i] = 1
    face = np.isin(lab, FACE_LABELS).astype(np.float32)
    body = ((lab != 0) & (keep < 0.5)).astype(np.float32)
    return keep, face, body


def gabor_orientation(img: np.ndarray, mask: np.ndarray, n: int = 32):
    g = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
    resp = []
    for i in range(n):
        k = cv2.getGaborKernel((17, 17), 1.8, np.pi * i / n, 4.0, 0.75, 0, ktype=cv2.CV_32F)
        resp.append(np.abs(cv2.filter2D(g, cv2.CV_32F, k - k.mean())))
    resp = np.stack(resp, 0)
    theta = np.pi * resp.argmax(0) / n + np.pi / 2
    mx = resp.max(0)
    conf = (mx - np.median(resp, 0)) / (mx + 1e-6)
    c2 = cv2.GaussianBlur(np.cos(2 * theta) * conf, (0, 0), 2.0)
    s2 = cv2.GaussianBlur(np.sin(2 * theta) * conf, (0, 0), 2.0)
    return (0.5 * np.arctan2(s2, c2)).astype(np.float32), (np.sqrt(c2 ** 2 + s2 ** 2) * mask).astype(np.float32)


def _raycast_hits(mesh: trimesh.Trimesh, cam: Cameras, size: int):
    R, t, K = cam.R[0].numpy().astype(np.float64), cam.t[0].numpy().astype(np.float64), cam.K[0].numpy().astype(np.float64)
    pos = -R.T @ t
    ys, xs = np.mgrid[0:size, 0:size]
    d = np.stack([(xs + 0.5 - K[0, 2]) / K[0, 0], (ys + 0.5 - K[1, 2]) / K[1, 1], np.ones(xs.shape)], -1).reshape(-1, 3) @ R
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    loc, ri, tri = mesh.ray.intersects_location(np.repeat(pos[None], d.shape[0], 0), d, multiple_hits=False)
    hit = np.full((size * size, 3), np.nan)
    hit[ri] = loc
    nrm = np.zeros((size * size, 3))
    nrm[ri] = mesh.face_normals[tri]
    light = np.array([0.2, 0.3, 1.0]) / np.linalg.norm([0.2, 0.3, 1.0])
    img = np.full((size * size, 3), 235.0)
    img[ri] = np.array([224, 172, 140.0]) * (0.35 + 0.65 * np.clip(nrm[ri] @ light, 0, 1))[:, None]
    return img.reshape(size, size, 3).astype(np.uint8), hit.reshape(size, size, 3)


def template_landmarks(mesh: trimesh.Trimesh, landmarker: Landmarker, cache: str | None = None, size: int = 512):
    if cache and os.path.exists(cache):
        d = np.load(cache)
        return d["lm3d"], d["ok"]
    pts = []
    for yaw in (0.0, -15.0, 15.0):
        cam = make_cameras([yaw], [0.0], 15.0, 0.7, 230.0, size, (0.0, 30.0, 0.0))
        img, hit = _raycast_hits(mesh, cam, size)
        lm = landmarker(img)
        if lm is None:
            continue
        p = np.full((len(lm), 3), np.nan)
        xi, yi = np.round(lm[:, 0]).astype(int), np.round(lm[:, 1]).astype(int)
        ok = (xi >= 0) & (xi < size) & (yi >= 0) & (yi < size)
        p[ok] = hit[yi[ok], xi[ok]]
        pts.append(p)
    if not pts:
        raise RuntimeError("no landmarks detected on the template head renders")
    lm3d = np.nanmedian(np.stack(pts), 0)
    ok = np.isfinite(lm3d).all(1)
    lm3d = np.nan_to_num(lm3d)
    if cache:
        np.savez(cache, lm3d=lm3d, ok=ok)
    return lm3d, ok


def _rodrigues(r):
    th = r.norm() + 1e-12
    k = r / th
    Kx = torch.zeros(3, 3, dtype=r.dtype)
    Kx[0, 1], Kx[0, 2], Kx[1, 0], Kx[1, 2], Kx[2, 0], Kx[2, 1] = -k[2], k[1], k[2], -k[0], -k[1], k[0]
    return torch.eye(3, dtype=r.dtype) + torch.sin(th) * Kx + (1 - torch.cos(th)) * Kx @ Kx


def fit_camera(lm2d: np.ndarray, lm3d: np.ndarray, ok: np.ndarray, size: int = 512, idx=STABLE):
    idx = [i for i in idx if ok[i]]
    X = lm3d[idx].astype(np.float64)
    x = lm2d[idx, :2].astype(np.float64)
    best = None
    for fov in (8, 10, 12, 15, 18, 22, 28):
        f = 0.5 * size / np.tan(np.radians(fov) / 2)
        K = np.array([[f, 0, size / 2], [0, f, size / 2], [0, 0, 1]])
        _, rv, tv = cv2.solvePnP(X, x, K, None, flags=cv2.SOLVEPNP_EPNP)
        _, rv, tv = cv2.solvePnP(X, x, K, None, rv, tv, useExtrinsicGuess=True, flags=cv2.SOLVEPNP_ITERATIVE)
        err = np.linalg.norm(cv2.projectPoints(X, rv, tv, K, None)[0][:, 0] - x, axis=1).mean()
        if best is None or err < best[0] - 0.05:
            best = (err, rv, tv, K)
    _, rv, tv, K = best
    Xt, xt, Kt = torch.tensor(X), torch.tensor(x), torch.tensor(K)
    rvec = torch.tensor(rv[:, 0], requires_grad=True)
    tvec = torch.tensor(tv[:, 0], requires_grad=True)
    ls = torch.zeros(3, dtype=torch.float64, requires_grad=True)
    opt = torch.optim.Adam([rvec, tvec, ls], lr=1e-2)
    for it in range(600):
        s = torch.exp(ls.clamp(-0.15, 0.15))
        xc = (Xt * s) @ _rodrigues(rvec).T + tvec
        px = xc[:, :2] / xc[:, 2:3] * Kt[0, 0] + Kt[0, 2]
        loss = (px - xt).norm(dim=1).mean() + 2.0 * (ls ** 2).sum()
        opt.zero_grad()
        loss.backward()
        opt.step()
        if it == 300:
            for g in opt.param_groups:
                g["lr"] = 2e-3
    s = torch.exp(ls.clamp(-0.15, 0.15)).detach().numpy()
    return dict(R=_rodrigues(rvec).detach().numpy(), t=tvec.detach().numpy(), K=K, head_scale=s, size=size, err=float(loss.item()))


def camera(c: dict, fold_scale=False) -> Cameras:
    R = np.asarray(c["R"], np.float64)
    if fold_scale:
        R = R @ np.diag(c["head_scale"])
    return Cameras(torch.tensor(R, dtype=torch.float32)[None], torch.tensor(c["t"], dtype=torch.float32)[None],
                   torch.tensor(c["K"], dtype=torch.float32)[None], int(c["size"]))


def reframe(img: np.ndarray, cam: dict, masks=(), fill: float = 0.5, head_height: float = 230.0):
    S = img.shape[0]
    K = np.asarray(cam["K"], np.float64)
    cur = K[0, 0] * head_height / float(np.asarray(cam["t"])[2]) / S
    p = max(1.0, cur / fill)
    k = int(round(S / p))
    o = (S - k) // 2
    bg = np.median(np.concatenate([img[0], img[-1], img[:, 0], img[:, -1]]), 0)
    out = np.empty_like(img)
    out[:] = bg.astype(np.uint8)
    out[o:o + k, o:o + k] = cv2.resize(img, (k, k), interpolation=cv2.INTER_AREA)
    ms = []
    for m in masks:
        mm = np.zeros((S, S), np.float32)
        mm[o:o + k, o:o + k] = cv2.resize(m.astype(np.float32), (k, k), interpolation=cv2.INTER_AREA)
        ms.append(mm > 0.5)
    K2 = K.copy()
    K2[0, 0] = K2[1, 1] = K[0, 0] * k / S
    K2[0, 2] = K2[1, 2] = o + K[0, 2] * k / S
    c2 = dict(R=(np.asarray(cam["R"]) @ np.diag(cam["head_scale"])).tolist(), t=np.asarray(cam["t"]).tolist(), K=K2.tolist(), size=S)
    return out, c2, ms


class Preprocessor:
    def __init__(self, template_mesh: trimesh.Trimesh, landmark_cache: str | None = None, device="cuda", size: int = 512,
                 parsing_model: str = PARSING_MODEL, landmarker_path: str | None = None):
        self.parser = FaceParser(device, parsing_model)
        self.landmarker = Landmarker(landmarker_path)
        self.lm3d, self.ok = template_landmarks(template_mesh, self.landmarker, landmark_cache, size)
        self.size = size

    @property
    def chin_y(self) -> float:
        return float(self.lm3d[CHIN, 1])

    def __call__(self, path: str):
        img = load_square(path, self.size)
        lm = self.landmarker(img)
        if lm is None:
            raise RuntimeError(f"{path}: no face found")
        hair, face, body = parse_masks(self.parser(img))
        theta, conf = gabor_orientation(img, hair)
        cam = fit_camera(lm, self.lm3d, self.ok, self.size)
        return dict(img=img, cues=Cues(hair, face, body, theta, conf), cam=cam, landmarks=lm)
