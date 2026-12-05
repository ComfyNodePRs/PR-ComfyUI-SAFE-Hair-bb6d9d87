"""Strands -> coloured glTF binary (.glb).

Each strand becomes renderable geometry with per-vertex colours (COLOR_0, linear RGB as glTF expects):
  tubes   - tapered polygonal tubes (looks right from every angle)
  ribbons - flat tapered strips facing away from the head, double-sided
  lines   - GL line primitives (tiny, 1-pixel lines in most viewers)
Positions stay in the canonical SAFE-Hair frame (x right, y up, z towards the face, origin at the head-box centre),
scaled from millimetres by `scale` (default: metres, the glTF convention).
"""
from __future__ import annotations

import json
import struct

import numpy as np

FLOAT, UINT16, UINT32 = 5126, 5123, 5125
ARRAY_BUFFER, ELEMENT_ARRAY_BUFFER = 34962, 34963
MODES = ("tubes", "ribbons", "lines")


def srgb_hex_to_linear(h: str) -> np.ndarray:
    h = h.strip().lstrip("#")
    if len(h) != 6:
        raise ValueError(f"colour must be 'auto' or a 6-digit sRGB hex such as e8bf7d, got {h!r}")
    c = np.array([int(h[i:i + 2], 16) for i in (0, 2, 4)], np.float64) / 255.0
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4).astype(np.float32)


def resample(pts: np.ndarray, cols: np.ndarray, n: int):
    """Resample every strand to n points, evenly spaced in arc length."""
    N, T, _ = pts.shape
    seg = np.linalg.norm(np.diff(pts, axis=1), axis=-1)
    s = np.concatenate([np.zeros((N, 1)), np.cumsum(seg, 1)], 1)
    s = s / np.maximum(s[:, -1:], 1e-9)
    q = np.linspace(0.0, 1.0, n)
    out_p = np.empty((N, n, 3), np.float32)
    out_c = np.empty((N, n, 3), np.float32)
    for i in range(N):
        si = s[i] if s[i, -1] > 0 else np.linspace(0, 1, T)
        for k in range(3):
            out_p[i, :, k] = np.interp(q, si, pts[i, :, k])
            out_c[i, :, k] = np.interp(q, si, cols[i, :, k])
    return out_p, out_c


def _normalize(v: np.ndarray, fallback: np.ndarray | None = None) -> np.ndarray:
    n = np.linalg.norm(v, axis=-1, keepdims=True)
    out = v / np.maximum(n, 1e-12)
    if fallback is not None:
        out = np.where(n > 1e-9, out, fallback)
    return out


def strand_frames(pts: np.ndarray):
    """Side and up vectors per point; side is perpendicular to the strand and to the outward direction."""
    tan = _normalize(np.gradient(pts, axis=1), np.array([0.0, -1.0, 0.0]))
    out = _normalize(pts)  # outward from the head centre, which is the canonical origin
    side = np.cross(tan, out)
    alt = np.cross(tan, np.array([0.0, 0.0, 1.0]))  # where the strand points straight out of the head
    weak = np.linalg.norm(side, axis=-1, keepdims=True) < 1e-3
    side = _normalize(np.where(weak, alt, side), np.array([1.0, 0.0, 0.0]))
    return side, np.cross(side, tan)


def taper(T: int, root: float, tip: float) -> np.ndarray:
    s = np.linspace(0.0, 1.0, T)
    return (root + (tip - root) * s ** 0.8).astype(np.float32)


def build_tubes(pts, cols, sides, root_r, tip_r):
    N, T, _ = pts.shape
    side, up = strand_frames(pts)
    r = taper(T, root_r, tip_r)[None, :, None, None]
    a = 2 * np.pi * np.arange(sides) / sides
    ring = np.cos(a)[None, None, :, None] * side[:, :, None] + np.sin(a)[None, None, :, None] * up[:, :, None]
    pos = (pts[:, :, None] + r * ring).reshape(-1, 3)
    nrm = ring.reshape(-1, 3)
    col = np.repeat(cols[:, :, None], sides, 2).reshape(-1, 3)
    base = (np.arange(N)[:, None, None] * T + np.arange(T - 1)[None, :, None]) * sides
    j = np.arange(sides)[None, None, :]
    v00, v01 = base + j, base + (j + 1) % sides
    v10, v11 = v00 + sides, v01 + sides
    tri = np.stack([np.stack([v00, v10, v11], -1), np.stack([v00, v11, v01], -1)], -2).reshape(-1, 3)
    tip = (np.arange(N) * T + T - 1) * sides  # close the tip with a fan
    fan = np.stack([np.repeat(tip, sides - 2), (tip[:, None] + np.arange(1, sides - 1)).ravel(),
                    (tip[:, None] + np.arange(2, sides)).ravel()], -1) if sides > 2 else np.zeros((0, 3), int)
    return pos, nrm, col, np.concatenate([tri, fan]), False


def build_ribbons(pts, cols, root_w, tip_w):
    N, T, _ = pts.shape
    side, up = strand_frames(pts)
    w = taper(T, root_w, tip_w)[None, :, None]
    pos = np.stack([pts - w * side, pts + w * side], 2).reshape(-1, 3)
    nrm = np.repeat(up[:, :, None], 2, 2).reshape(-1, 3)
    col = np.repeat(cols[:, :, None], 2, 2).reshape(-1, 3)
    base = (np.arange(N)[:, None] * T + np.arange(T - 1)[None]) * 2
    tri = np.stack([np.stack([base, base + 2, base + 3], -1), np.stack([base, base + 3, base + 1], -1)], -2).reshape(-1, 3)
    return pos, nrm, col, tri, True


def build_lines(pts, cols):
    N, T, _ = pts.shape
    base = np.arange(N)[:, None] * T + np.arange(T - 1)[None]
    return pts.reshape(-1, 3), None, cols.reshape(-1, 3), np.stack([base, base + 1], -1).reshape(-1, 2), False


class _GlbWriter:
    def __init__(self):
        self.bin = bytearray()
        self.views, self.accessors = [], []

    def add(self, arr, comp, typ, target, minmax=False, normalized=False) -> int:
        while len(self.bin) % 4:
            self.bin.append(0)
        data = np.ascontiguousarray(arr).tobytes()
        self.views.append(dict(buffer=0, byteOffset=len(self.bin), byteLength=len(data), target=target))
        self.bin += data
        acc = dict(bufferView=len(self.views) - 1, componentType=comp, count=int(arr.shape[0]), type=typ)
        if normalized:
            acc["normalized"] = True
        if minmax:
            acc["min"] = arr.min(0).astype(float).tolist()
            acc["max"] = arr.max(0).astype(float).tolist()
        self.accessors.append(acc)
        return len(self.accessors) - 1

    def to_bytes(self, gltf: dict) -> bytes:
        while len(self.bin) % 4:
            self.bin.append(0)
        gltf["buffers"] = [dict(byteLength=len(self.bin))]
        gltf["bufferViews"] = self.views
        gltf["accessors"] = self.accessors
        js = json.dumps(gltf, separators=(",", ":")).encode()
        js += b" " * (-len(js) % 4)
        total = 12 + 8 + len(js) + 8 + len(self.bin)
        return (struct.pack("<III", 0x46546C67, 2, total) + struct.pack("<II", len(js), 0x4E4F534A) + js
                + struct.pack("<II", len(self.bin), 0x004E4942) + bytes(self.bin))


def strands_to_glb(points: np.ndarray, colors: np.ndarray | None, mode: str = "tubes", sides: int = 3,
                   root_radius: float = 0.25, tip_radius: float = 0.08, max_strands: int = 0, n_points: int = 0,
                   color: str = "auto", roughness: float = 0.55, scale: float = 0.001, seed: int = 0,
                   extras: dict | None = None):
    """points (N, T, 3) in mm, colors (N, T, 3) linear RGB or None. Returns (glb bytes, stats dict)."""
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}")
    pts = np.asarray(points, np.float32)
    if color.strip().lower() != "auto":
        cols = np.broadcast_to(srgb_hex_to_linear(color), pts.shape).copy()
    elif colors is not None:
        cols = np.asarray(colors, np.float32)
    else:
        cols = np.broadcast_to(srgb_hex_to_linear("3f3832"), pts.shape).copy()
    if max_strands and max_strands < pts.shape[0]:
        keep = np.sort(np.random.default_rng(seed).choice(pts.shape[0], max_strands, replace=False))
        pts, cols = pts[keep], cols[keep]
    if n_points and n_points != pts.shape[1]:
        pts, cols = resample(pts, cols, max(2, n_points))
    N, T, _ = pts.shape

    if mode == "tubes":
        pos, nrm, col, idx, double = build_tubes(pts, cols, max(2, sides), root_radius, tip_radius)
    elif mode == "ribbons":
        pos, nrm, col, idx, double = build_ribbons(pts, cols, root_radius, tip_radius)
    else:
        pos, nrm, col, idx, double = build_lines(pts, cols)
    prim_mode = 1 if mode == "lines" else 4

    pos = (pos * scale).astype(np.float32)
    rgba = np.concatenate([np.clip(col, 0, 1), np.ones((len(col), 1), np.float32)], 1)
    rgba = np.round(rgba * 65535).astype(np.uint16)

    w = _GlbWriter()
    attrs = {"POSITION": w.add(pos, FLOAT, "VEC3", ARRAY_BUFFER, minmax=True)}
    if nrm is not None:
        attrs["NORMAL"] = w.add(_normalize(nrm).astype(np.float32), FLOAT, "VEC3", ARRAY_BUFFER)
    attrs["COLOR_0"] = w.add(rgba, UINT16, "VEC4", ARRAY_BUFFER, normalized=True)
    big = len(pos) > 65535
    ind = w.add(idx.reshape(-1).astype(np.uint32 if big else np.uint16), UINT32 if big else UINT16, "SCALAR",
                ELEMENT_ARRAY_BUFFER)
    gltf = {
        "asset": {"version": "2.0", "generator": "ComfyUI-SAFE-Hair"},
        "scene": 0,
        "scenes": [{"nodes": [0]}],
        "nodes": [{"name": "hair", "mesh": 0}],
        "meshes": [{"name": "hair", "primitives": [{"attributes": attrs, "indices": ind, "mode": prim_mode, "material": 0}]}],
        "materials": [{
            "name": "hair",
            "pbrMetallicRoughness": {"baseColorFactor": [1, 1, 1, 1], "metallicFactor": 0.0, "roughnessFactor": roughness},
            "doubleSided": bool(double),
        }],
        "extras": dict(extras or {}, strands=int(N), points_per_strand=int(T), mode=mode),
    }
    data = w.to_bytes(gltf)
    stats = dict(strands=int(N), points=int(T), vertices=int(len(pos)),
                 primitives=int(len(idx)), kind="segments" if prim_mode == 1 else "triangles", bytes=len(data))
    return data, stats
