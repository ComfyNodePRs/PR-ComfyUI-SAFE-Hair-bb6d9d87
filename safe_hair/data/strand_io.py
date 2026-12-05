from __future__ import annotations

import struct
from typing import List, Optional, Sequence

import numpy as np
import torch

Strands = List[np.ndarray]


def read_usc_data(path: str) -> Strands:
    with open(path, "rb") as f:
        n = struct.unpack("i", f.read(4))[0]
        out = []
        for _ in range(n):
            m = struct.unpack("i", f.read(4))[0]
            if m <= 0:
                continue
            pts = np.frombuffer(f.read(12 * m), dtype=np.float32).reshape(m, 3)
            out.append(np.array(pts))
    return out


def write_usc_data(path: str, strands: Sequence[np.ndarray]):
    with open(path, "wb") as f:
        f.write(struct.pack("i", len(strands)))
        for s in strands:
            s = np.asarray(s, np.float32)
            f.write(struct.pack("i", s.shape[0]))
            f.write(s.tobytes())


def read_yuksel_hair(path: str) -> Strands:
    with open(path, "rb") as f:
        hdr = f.read(128)
        magic = hdr[:4]
        if magic != b"HAIR":
            raise ValueError(f"{path}: bad HAIR magic {magic!r}")
        n_strands, n_points, flags, d_segments = struct.unpack("<IIII", hdr[4:20])
        has_seg, has_pts = flags & 1, flags & 2
        if not has_pts:
            raise ValueError("HAIR file without points array")
        if has_seg:
            segs = np.frombuffer(f.read(2 * n_strands), dtype=np.uint16).astype(np.int64)
        else:
            segs = np.full(n_strands, d_segments, dtype=np.int64)
        pts = np.frombuffer(f.read(12 * n_points), dtype=np.float32).reshape(n_points, 3)
    counts = segs + 1
    offs = np.concatenate([[0], np.cumsum(counts)])
    return [np.array(pts[offs[i] : offs[i + 1]]) for i in range(n_strands)]


def write_yuksel_hair(path: str, strands: Sequence[np.ndarray], thickness: float = 0.1):
    counts = np.array([len(s) for s in strands], dtype=np.int64)
    segs = (counts - 1).astype(np.uint16)
    pts = np.concatenate([np.asarray(s, np.float32) for s in strands], 0)
    flags = 1 | 2
    hdr = b"HAIR" + struct.pack("<IIII", len(strands), pts.shape[0], flags, 0)
    hdr += struct.pack("<f", thickness) + struct.pack("<f", 1.0) + struct.pack("<fff", 0.4, 0.3, 0.2)
    hdr += b"safe_hair export".ljust(88, b"\0")
    assert len(hdr) == 128
    with open(path, "wb") as f:
        f.write(hdr)
        f.write(segs.tobytes())
        f.write(pts.tobytes())


def read_npz_strands(path: str) -> Strands:
    d = np.load(path, allow_pickle=True)
    if "strands" in d:
        return [np.asarray(s, np.float32) for s in d["strands"]]
    pts, lengths = d["pts"], d["lengths"]
    return [np.asarray(pts[i, : lengths[i]], np.float32) for i in range(pts.shape[0])]


def read_strands(path: str) -> Strands:
    p = path.lower()
    if p.endswith(".data"):
        return read_usc_data(path)
    if p.endswith(".hair"):
        return read_yuksel_hair(path)
    if p.endswith(".npz"):
        return read_npz_strands(path)
    raise ValueError(f"unsupported strand file {path}")




def _smooth_uv_noise(rng: np.random.Generator, res: int = 16, octaves: int = 2) -> callable:
    grids = [rng.standard_normal((res * 2**o + 1, res * 2**o + 1)) / (2**o) for o in range(octaves)]

    def f(uv: np.ndarray) -> np.ndarray:
        out = np.zeros(uv.shape[:-1])
        for g in grids:
            n = g.shape[0] - 1
            x = np.clip(uv[..., 0], 0, 1) * n
            y = np.clip(uv[..., 1], 0, 1) * n
            x0, y0 = np.floor(x).astype(int).clip(0, n - 1), np.floor(y).astype(int).clip(0, n - 1)
            fx, fy = x - x0, y - y0
            out += (
                g[y0, x0] * (1 - fx) * (1 - fy) + g[y0, x0 + 1] * fx * (1 - fy) + g[y0 + 1, x0] * (1 - fx) * fy + g[y0 + 1, x0 + 1] * fx * fy
            )
        return out

    return f


def synth_hairstyle(template, rng: np.random.Generator, n_strands: Optional[int] = None, n_pts: int = 48, style: Optional[dict] = None) -> tuple[Strands, dict]:
    if style is None:
        length_class = rng.choice(["short", "medium", "long"], p=[0.35, 0.35, 0.3])
        base_len = {"short": rng.uniform(30, 80), "medium": rng.uniform(80, 180), "long": rng.uniform(180, 380)}[length_class]
        style = dict(
            length_class=str(length_class),
            base_len=float(base_len),
            len_var=float(rng.uniform(0.1, 0.5)),
            gravity=float(rng.uniform(0.15, 0.9)),
            curl_amp=float(rng.choice([0.0, rng.uniform(0.1, 0.5), rng.uniform(0.5, 1.4)], p=[0.45, 0.35, 0.2])),
            curl_freq=float(rng.uniform(0.15, 0.6)),
            part=float(rng.uniform(-0.25, 0.25)),
            part_strength=float(rng.uniform(0.0, 1.0)),
            back_flow=float(rng.uniform(-0.3, 0.6)),
            frizz=float(rng.uniform(0.0, 0.15)),
            coverage=float(rng.uniform(0.85, 1.0)),
            hairline_shrink=float(rng.uniform(0.0, 0.12)),
        )
    if n_strands is None:
        n_strands = int(rng.integers(12000, 36000))

    uv = rng.uniform(0, 1, size=(n_strands * 3, 2)).astype(np.float32)
    uv_t = torch.as_tensor(uv)
    inside = template.uv_in_scalp(uv_t).numpy()

    r = np.linalg.norm(uv - 0.5, axis=1) * 2
    inside &= r < (1.0 - style["hairline_shrink"]) * 1.0 + 0.0
    uv = uv[inside][:n_strands]
    uv_t = torch.as_tensor(uv)
    root = template.psi(uv_t).numpy().astype(np.float64)
    nrm = template.normal(uv_t).numpy().astype(np.float64)
    N = root.shape[0]

    if style["coverage"] < 0.97:
        blob = _smooth_uv_noise(rng, res=6, octaves=1)(uv)
        keep = blob > np.quantile(blob, 1 - style["coverage"])
        uv, root, nrm = uv[keep], root[keep], nrm[keep]
        N = root.shape[0]

    len_field = _smooth_uv_noise(rng, res=8)(uv)
    lengths = style["base_len"] * np.exp(style["len_var"] * len_field)

    lengths *= 1.0 + 0.3 * style["back_flow"] * (0.5 - uv[:, 1])
    lengths = np.clip(lengths, 15.0, 500.0)
    ds = lengths / (n_pts - 1)

    side = np.sign(uv[:, 0] - (0.5 + style["part"]))
    side[side == 0] = 1
    comb = np.stack([side * style["part_strength"], np.zeros(N), -style["back_flow"] * np.ones(N)], 1)

    phase = rng.uniform(0, 2 * np.pi, N)
    frizz = style["frizz"]

    pts = np.zeros((N, n_pts, 3), np.float64)
    pts[:, 0] = root
    d = nrm.copy()
    g = np.array([0.0, -1.0, 0.0])
    sdf = lambda p: template.sdf(torch.as_tensor(p, dtype=torch.float32)).numpy()
    for t in range(1, n_pts):
        s = t / (n_pts - 1)

        w_n = np.exp(-s * 6.0)
        grav = style["gravity"] * (1.0 - w_n)
        target = w_n * nrm + 0.6 * comb + grav * g

        if style["curl_amp"] > 0:
            ang = phase + 2 * np.pi * style["curl_freq"] * t

            a = np.cross(d, g)
            a_n = np.linalg.norm(a, axis=1, keepdims=True) + 1e-9
            a = a / a_n
            b = np.cross(d, a)
            target = target + style["curl_amp"] * (np.cos(ang)[:, None] * a + np.sin(ang)[:, None] * b)
        if frizz > 0:
            target = target + frizz * rng.standard_normal((N, 3))
        d = 0.55 * d + 0.45 * target
        d /= np.linalg.norm(d, axis=1, keepdims=True) + 1e-9
        nxt = pts[:, t - 1] + d * ds[:, None]

        for _ in range(2):
            sd = sdf(nxt)
            pen = sd < 2.0
            if not pen.any():
                break
            n_out = template.sdf_grad(torch.as_tensor(nxt[pen], dtype=torch.float32)).numpy().astype(np.float64)
            nxt[pen] += n_out * (2.0 - sd[pen])[:, None]

            d_pen = d[pen] - np.minimum((d[pen] * n_out).sum(1, keepdims=True), 0) * n_out
            d[pen] = d_pen / (np.linalg.norm(d_pen, axis=1, keepdims=True) + 1e-9)
        pts[:, t] = nxt
    strands = [p.astype(np.float32) for p in pts]
    return strands, style
