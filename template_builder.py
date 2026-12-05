"""Head template builder, adapted from SAFE-Hair/scripts/build_template.py (same algorithm, callable from a node)."""
from __future__ import annotations

import glob
import os

import numpy as np
import torch
import trimesh
from scipy import ndimage
from skimage.measure import marching_cubes

from types import SimpleNamespace

from .safe_hair.data.strand_io import read_strands
from .safe_hair.refine import Torso, smin
from .safe_hair.scalp.template import sphere_dir_to_uv, sphere_uv_to_dir


def load_head(path: str) -> trimesh.Trimesh:
    m = trimesh.load(path, force="mesh", process=True)
    m.merge_vertices()
    m.remove_unreferenced_vertices()
    return m


def raycast_lut(mesh: trimesh.Trimesh, centre: np.ndarray, bounds: np.ndarray, res: int, hit: str = "first"):
    us = (np.arange(res) + 0.5) / res
    v, u = np.meshgrid(us, us, indexing="ij")
    raw = np.stack([bounds[0] + u * (bounds[1] - bounds[0]), bounds[2] + v * (bounds[3] - bounds[2])], -1).reshape(-1, 2)
    dirs = sphere_uv_to_dir(torch.as_tensor(raw)).numpy().astype(np.float64)
    dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
    origins = np.repeat(centre[None].astype(np.float64), dirs.shape[0], 0)
    loc, ray_idx, tri_idx = mesh.ray.intersects_location(origins, dirs, multiple_hits=True)
    t = ((loc - origins[ray_idx]) * dirs[ray_idx]).sum(1)
    order = np.lexsort((t if hit == "first" else -t, ray_idx))
    ray_sorted = ray_idx[order]
    keep = order[np.r_[True, ray_sorted[1:] != ray_sorted[:-1]]]
    pos = np.zeros((dirs.shape[0], 3))
    nrm = np.zeros((dirs.shape[0], 3))
    r, p, f = ray_idx[keep], loc[keep], tri_idx[keep]
    bary = trimesh.triangles.points_to_barycentric(mesh.triangles[f], p)
    n = (mesh.vertex_normals[mesh.faces[f]] * bary[:, :, None]).sum(1)
    pos[r] = p
    nrm[r] = n / (np.linalg.norm(n, axis=1, keepdims=True) + 1e-12)
    hit = np.zeros(dirs.shape[0], bool)
    hit[r] = True
    if not hit.all():
        print(f"[warn] {int((~hit).sum())} rays missed the head; filling from neighbours")
        miss = ~hit.reshape(res, res)
        idx = ndimage.distance_transform_edt(miss, return_distances=False, return_indices=True)
        pos = pos.reshape(res, res, 3)[idx[0], idx[1]].reshape(-1, 3)
        nrm = nrm.reshape(res, res, 3)[idx[0], idx[1]].reshape(-1, 3)
    flip = (nrm * dirs).sum(1) < 0
    nrm[flip] *= -1
    return pos.reshape(res, res, 3).astype(np.float32), nrm.reshape(res, res, 3).astype(np.float32)


def clean_sign(sdf: np.ndarray) -> np.ndarray:
    lab, _ = ndimage.label(sdf >= 0)
    outside = lab == lab[0, 0, 0]
    lab, _ = ndimage.label(~outside)
    inside = lab == np.argmax(np.bincount(lab.ravel())[1:]) + 1
    return np.where(inside, -np.abs(sdf), np.abs(sdf)).astype(np.float32)


def voxel_sdf(mesh: trimesh.Trimesh, pitch: float, pad: float, band: float = 3.0):
    lo = mesh.bounds[0] - pad
    hi = mesh.bounds[1] + pad
    shape = np.ceil((hi - lo) / pitch).astype(int) + 1
    hi = lo + (shape - 1) * pitch
    pts, _ = trimesh.sample.sample_surface(mesh, int(mesh.area / (0.05 * pitch * pitch)), seed=0)
    ijk = np.round((np.concatenate([pts, mesh.vertices]) - lo) / pitch).astype(int)
    surf = np.zeros(shape, bool)
    surf[ijk[:, 0], ijk[:, 1], ijk[:, 2]] = True
    sealed = ndimage.binary_dilation(surf, iterations=1)
    inside = ndimage.binary_erosion(ndimage.binary_fill_holes(sealed), iterations=1) | surf
    if inside.mean() < 2 * surf.mean():
        raise RuntimeError("voxel fill failed: the head mesh is probably not closed")
    outside = ~inside
    sdf = np.where(outside, ndimage.distance_transform_edt(outside) * pitch - 0.5 * pitch, -(ndimage.distance_transform_edt(inside) * pitch - 0.5 * pitch))
    near = np.abs(sdf) < band + pitch
    idx = np.nonzero(near)
    centres = lo + np.stack(idx, -1) * pitch
    closest, dist, tri = trimesh.proximity.closest_point(mesh, centres)
    side = ((centres - closest) * mesh.face_normals[tri]).sum(1)
    sdf[idx] = np.where(side < 0, -dist, dist)
    return clean_sign(sdf).transpose(2, 1, 0), lo.astype(np.float32), hi.astype(np.float32)


def smoothstep(e0, e1, x):
    t = np.clip((x - e0) / (e1 - e0), 0, 1)
    return t * t * (3 - 2 * t)


def capsule(p: torch.Tensor, a, b, r: float) -> torch.Tensor:
    a, b = torch.tensor(a, dtype=p.dtype), torch.tensor(b, dtype=p.dtype)
    t = (((p - a) @ (b - a)) / ((b - a) @ (b - a))).clamp(0, 1)
    return (p - a - t[:, None] * (b - a)).norm(dim=-1) - r


def taubin(v: np.ndarray, f: np.ndarray, iters: int = 10, lam: float = 0.5, mu: float = -0.53) -> np.ndarray:
    e = np.unique(np.sort(np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]), 1), axis=0)
    e = np.concatenate([e, e[:, ::-1]])
    deg = np.bincount(e[:, 0], minlength=len(v))[:, None].astype(np.float64)
    v = v.astype(np.float64)
    for _ in range(iters):
        for s in (lam, mu):
            nb = np.zeros_like(v)
            np.add.at(nb, e[:, 0], v[e[:, 1]])
            v = v + s * (nb / deg - v)
    return v


def bust_mesh(mesh: trimesh.Trimesh, pitch: float, bottom: float = -235.0, k: float = 30.0, bevel: float = 8.0):
    sv, sf = trimesh.remesh.subdivide_loop(mesh.vertices, mesh.faces, iterations=2)
    sdf, lo, _ = voxel_sdf(trimesh.Trimesh(sv, sf, process=False), pitch, pad=60.0)
    head, lo = sdf.transpose(2, 1, 0), lo.astype(np.float64)
    top = lo + (np.array(head.shape) - 1) * pitch
    n0 = np.maximum(np.ceil((lo - np.array([-240.0, bottom - 6.0, -200.0])) / pitch), 0).astype(int)
    n1 = np.maximum(np.ceil((np.array([240.0, 240.0, 200.0]) - top) / pitch), 0).astype(int)
    d = np.pad(head, list(zip(n0, n1)), constant_values=float(head.max()))
    glo = lo - n0 * pitch
    ax = [glo[i] + np.arange(d.shape[i]) * pitch for i in range(3)]

    def box(ranges):
        sl = tuple(slice(np.searchsorted(a, r0), np.searchsorted(a, r1)) for a, (r0, r1) in zip(ax, ranges))
        return sl, np.stack(np.meshgrid(*[a[s] for a, s in zip(ax, sl)], indexing="ij"), -1)

    x, y, z = mesh.vertices.T
    ear = (np.abs(x) > 62) & (y > -75) & (y < 45) & (z < 40)
    nose = (np.abs(x) < 24) & (y > -70) & (y < 20) & (z > 88)
    hull = trimesh.convex.convex_hull(mesh.vertices[(z > -20) & ~ear & ~nose])
    nrm = torch.tensor(hull.face_normals.T, dtype=torch.float32)
    off = torch.tensor((hull.face_normals * hull.triangles[:, 0]).sum(1), dtype=torch.float32)
    sl, P = box([(-95, 95), (-180, 90), (-20, 170)])
    dh = torch.cat([(c @ nrm - off).max(1).values for c in torch.tensor(P.reshape(-1, 3), dtype=torch.float32).split(1 << 18)])
    dh = ndimage.gaussian_filter(dh.numpy().reshape(P.shape[:3]), 8.0 / pitch)
    w = smoothstep(10, 50, P[..., 2]) * smoothstep(-150, -112, P[..., 1]) * (1 - smoothstep(45, 75, P[..., 1])) \
        * (1 - smoothstep(50, 70, np.abs(P[..., 0])))
    hs = d[sl]
    d[sl] = hs + np.clip(4 * w, 0, 1) * (ndimage.gaussian_filter(hs + w * (dh - hs), 4.0 / pitch) - hs)

    sl, P = box([(-110, 110), (-200, -40), (-140, 60)])
    w = (1 - smoothstep(-5, 35, P[..., 2])) * smoothstep(-185, -150, P[..., 1]) * (1 - smoothstep(-90, -60, P[..., 1]))
    hs = d[sl]
    d[sl] = hs + w * (ndimage.gaussian_filter(hs, 6.0 / pitch) - hs)

    G = np.stack(np.meshgrid(*ax, indexing="ij"), -1)
    nx, nz, nr, ny0, ny1 = Torso().neck
    body = torch.cat([smin(Torso._cylinder(c, nx, nz, nr, nr, ny0, ny1), capsule(c, (0.0, -290.0, -21.0), (0.0, -100.0, -42.0), 55.0), k)
                      for c in torch.tensor(G.reshape(-1, 3), dtype=torch.float32).split(1 << 20)])
    out = smin(torch.as_tensor(d), body.reshape(G.shape[:3]), k)
    out = -smin(-out, torch.as_tensor(G[..., 1] - bottom, dtype=out.dtype), bevel).numpy()
    out[[0, -1]] = out[:, [0, -1]] = out[:, :, [0, -1]] = 1.0
    verts, faces, _, _ = marching_cubes(out, 0.0, spacing=(pitch,) * 3)
    verts = taubin(verts + glo, faces)
    if trimesh.Trimesh(verts, faces, process=False).volume < 0:
        faces = faces[:, ::-1]
    return verts.astype(np.float32), faces.astype(np.int32)


def build_template_file(head: str, roots_from: str, out: str, glob_pattern: str = "*.data", src_scale: float = 1000.0,
                        lut_res: int = 512, uv_margin: float = 0.02, sdf_pitch: float = 1.5, mask_dilate: float = 1.5,
                        hit: str = "first", log=print):
    """Build the SAFE-Hair head template (same steps as SAFE-Hair/scripts/build_template.py)."""
    print = log  # noqa: A001 - route progress messages to the caller
    args = SimpleNamespace(head=head, roots_from=roots_from, glob=glob_pattern, out=out, src_scale=src_scale, lut_res=lut_res,
                           uv_margin=uv_margin, sdf_pitch=sdf_pitch, mask_dilate=mask_dilate, hit=hit)

    mesh_src = load_head(args.head)
    offset = (mesh_src.bounds[0] + mesh_src.bounds[1]) / 2.0
    mesh = mesh_src.copy()
    mesh.apply_translation(-offset)
    mesh.apply_scale(args.src_scale)
    print(f"head: {len(mesh.vertices)} verts, bounds (mm) {mesh.bounds.round(1).tolist()}")
    centre = np.zeros(3, np.float32)

    files = sorted(glob.glob(os.path.join(args.roots_from, "**", args.glob), recursive=True))
    assert files, f"no reference hairstyles under {args.roots_from}"
    roots_all, grown = None, None
    for i, fp in enumerate(files):
        strands = read_strands(fp)
        r = np.stack([s[0] for s in strands]).astype(np.float64)
        g = np.array([len(s) > 1 for s in strands])
        if roots_all is None:
            roots_all, grown = r, g
            continue
        if r.shape == roots_all.shape and np.abs(r - roots_all).max() < 1e-5:
            grown |= g
        else:
            print(f"[warn] {os.path.basename(fp)} does not share the reference root layout; skipped")
    print(f"root layout: {roots_all.shape[0]} roots, {int(grown.sum())} grow hair in at least one of {len(files)} styles")
    roots = (roots_all - offset) * args.src_scale
    dirs = torch.as_tensor(roots - centre).float()
    dirs = dirs / dirs.norm(dim=-1, keepdim=True)
    raw = sphere_dir_to_uv(dirs).numpy()
    raw_g = raw[grown]
    b = np.array([raw_g[:, 0].min(), raw_g[:, 0].max(), raw_g[:, 1].min(), raw_g[:, 1].max()])
    span = np.array([b[1] - b[0], b[3] - b[2]])
    bounds = np.array([b[0] - args.uv_margin * span[0], b[1] + args.uv_margin * span[0], b[2] - args.uv_margin * span[1], b[3] + args.uv_margin * span[1]], np.float32)
    print(f"spherical bounds {bounds.round(4).tolist()}")

    res = args.lut_res
    uv = np.stack([(raw[:, 0] - bounds[0]) / (bounds[1] - bounds[0]), (raw[:, 1] - bounds[2]) / (bounds[3] - bounds[2])], -1)
    pos_lut, nrm_lut = raycast_lut(mesh, centre, bounds, res, args.hit)
    lut_t = torch.as_tensor(pos_lut).permute(2, 0, 1)[None]
    g = torch.as_tensor(uv[grown] * 2 - 1, dtype=torch.float32).reshape(1, 1, -1, 2)
    rec = torch.nn.functional.grid_sample(lut_t, g, mode="bilinear", align_corners=False)[0, :, 0].T.numpy()
    err = np.linalg.norm(rec - roots[grown], axis=1)
    print(f"psi(uv(root)) vs root: median {np.median(err):.3f}mm  p99 {np.percentile(err, 99):.3f}mm  max {err.max():.3f}mm")
    pix = np.clip((uv * res).astype(int), 0, res - 1)
    foot = np.zeros((res, res), bool)
    foot[pix[grown, 1], pix[grown, 0]] = True

    from scipy.spatial import cKDTree

    dnn, _ = cKDTree(pix[grown].astype(np.float64)).query(pix[grown].astype(np.float64), k=2)
    rad = max(1, int(round(args.mask_dilate * np.mean(dnn[:, 1]))))
    yy, xx = np.mgrid[-rad : rad + 1, -rad : rad + 1]
    disk = (xx**2 + yy**2) <= rad * rad
    mask = ndimage.binary_dilation(foot, structure=disk)
    mask = ndimage.binary_fill_holes(ndimage.binary_closing(mask, structure=disk, iterations=2))
    mask = ndimage.binary_erosion(mask, structure=disk) | foot
    mask = ndimage.binary_fill_holes(mask)
    print(f"scalp mask: {mask.mean() * 100:.1f}% of the UV square (dilation radius {rad}px)")

    sdf, lo, hi = voxel_sdf(mesh, args.sdf_pitch, pad=60.0)
    print(f"sdf grid {sdf.shape} pitch {args.sdf_pitch}mm")
    bust_v, bust_f = bust_mesh(mesh, args.sdf_pitch)
    print(f"mannequin bust: {len(bust_v)} verts")

    os.makedirs(os.path.dirname(os.path.abspath(args.out)) or ".", exist_ok=True)
    np.savez_compressed(
        args.out,
        vertices=mesh.vertices.astype(np.float32),
        faces=mesh.faces.astype(np.int32),
        centre=centre,
        bounds=bounds,
        pos_lut=pos_lut,
        nrm_lut=nrm_lut,
        mask_lut=mask,
        sdf=sdf,
        sdf_lo=lo,
        sdf_hi=hi,
        src_scale=np.float32(args.src_scale),
        src_offset=offset.astype(np.float32),
        root_layout=roots.astype(np.float32),
        bust_vertices=bust_v,
        bust_faces=bust_f,
    )
    print(f"wrote {args.out}")
