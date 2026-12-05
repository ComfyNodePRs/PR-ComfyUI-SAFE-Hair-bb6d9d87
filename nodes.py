"""ComfyUI nodes for SAFE-Hair: single-image strand hair reconstruction with colours, exported as GLB."""
from __future__ import annotations

import contextlib
import logging
import os

import numpy as np
import torch

import comfy.model_management as mm
import comfy.utils
import folder_paths
from comfy_api.latest import IO, UI, Types

from . import pipeline
from .glb_export import MODES, strands_to_glb

log = logging.getLogger("SAFE-Hair")

MODEL_FOLDER = "safe_hair"
SafeHairModel = IO.Custom("SAFEHAIR_MODEL")
SafeHairInput = IO.Custom("SAFEHAIR_INPUT")
SafeHairStrands = IO.Custom("SAFEHAIR_STRANDS")

EXTRA_FORMATS = {
    "glb only": [],
    "glb + npz": ["npz"],
    "glb + npz, obj, ply, hair, data": ["npz", "obj", "ply", "hair", "data"],
}


def model_dir() -> str:
    return os.path.join(folder_paths.models_dir, MODEL_FOLDER)


def checkpoint_options() -> list[str]:
    found = []
    if os.path.isdir(model_dir()):
        found = sorted(f for f in os.listdir(model_dir()) if f.endswith(".pt"))
    return list(dict.fromkeys(pipeline.CHECKPOINTS + found))


def to_uint8(image: torch.Tensor) -> np.ndarray:
    return (image[..., :3].clamp(0, 1).cpu().numpy() * 255).round().astype(np.uint8)


def to_image(arrs: list[np.ndarray]) -> torch.Tensor:
    return torch.from_numpy(np.stack(arrs).astype(np.float32) / 255.0)


@contextlib.contextmanager
def grad_enabled():
    """ComfyUI runs nodes under torch.inference_mode(); SAFE-Hair fits the camera and refines the strands with autograd,
    and tensors created in inference mode (including the loaded model's) cannot take part in it."""
    with torch.inference_mode(False), torch.enable_grad():
        yield


class _OnDevice:
    """Move the model to the compute device for one node run; back to the CPU afterwards when the loader asks to."""

    def __init__(self, m: pipeline.SafeHairModel):
        self.m = m

    def __enter__(self):
        dev = mm.get_torch_device()
        if self.m.device != dev:
            mm.free_memory(3 * 1024**3, dev)
        return self.m.to(dev)

    def __exit__(self, *exc):
        if getattr(self.m, "offload", False):
            self.m.to("cpu")
            mm.soft_empty_cache()


class SafeHairLoadModel(IO.ComfyNode):
    @classmethod
    def define_schema(cls):
        return IO.Schema(
            node_id="SafeHairLoadModel",
            display_name="SAFE-Hair Load Model",
            category="SAFE-Hair",
            description=(
                f"Loads SAFE-Hair from models/{MODEL_FOLDER}/. Missing files are downloaded there first: the checkpoint "
                "and curl bank (Hugging Face), the face parser, the MediaPipe face landmarker and DINOv2. The head template "
                "is built once from the USC-HairSalon head (a 3.5 GB download, deleted after the build)."
            ),
            inputs=[
                IO.Combo.Input("checkpoint", options=checkpoint_options(), default=pipeline.CHECKPOINTS[0],
                               tooltip=f"Checkpoint in models/{MODEL_FOLDER}/; the released one is downloaded when missing."),
                IO.Boolean.Input("offload_to_cpu", default=False,
                                 tooltip="Move the model back to system RAM after each node run, freeing about 2 GB of VRAM "
                                         "for other models, at the cost of a slower next run."),
            ],
            outputs=[SafeHairModel.Output(display_name="safe_hair_model")],
        )

    @classmethod
    def execute(cls, checkpoint, offload_to_cpu) -> IO.NodeOutput:
        os.makedirs(model_dir(), exist_ok=True)
        with grad_enabled():
            m = pipeline.load_model(model_dir(), checkpoint, "cpu")
        m.offload = offload_to_cpu
        return IO.NodeOutput(m)


class SafeHairPreprocess(IO.ComfyNode):
    @classmethod
    def define_schema(cls):
        return IO.Schema(
            node_id="SafeHairPreprocess",
            display_name="SAFE-Hair Preprocess Image",
            category="SAFE-Hair",
            description=(
                "Prepares a photo for SAFE-Hair: finds the face (also small faces in full-body shots), crops a "
                "head-and-shoulders portrait when needed, segments the hair, fits the template head and camera to the face "
                "landmarks and reframes the portrait like the training images."
            ),
            inputs=[
                SafeHairModel.Input("safe_hair_model"),
                IO.Image.Input("image", tooltip="Each image in the batch is prepared separately."),
                IO.Combo.Input("framing", options=["auto", "portrait crop", "full image"], default="auto",
                               tooltip="auto: crop a portrait around the face when the face is small in the image "
                                       "(full-body or wide shots). portrait crop: always crop. full image: never crop."),
                IO.Float.Input("crop_scale", default=4.0, min=2.5, max=8.0, step=0.1, round=0.01,
                               tooltip="Portrait crop size in face widths. Raise it for long or voluminous hair that the "
                                       "crop cuts off; lower it if the head comes out small."),
                IO.Float.Input("fill", default=0.5, min=0.3, max=0.7, step=0.01, round=0.01, advanced=True,
                               tooltip="Largest head height relative to the network input height (as --fill)."),
            ],
            outputs=[
                SafeHairInput.Output(display_name="safe_hair_input"),
                IO.Image.Output(display_name="network_input", tooltip="The reframed portrait the network sees."),
                IO.Mask.Output(display_name="hair_mask", tooltip="Hair segmentation of the network input."),
            ],
        )

    @classmethod
    def execute(cls, safe_hair_model, image, framing, crop_scale, fill) -> IO.NodeOutput:
        items, imgs, masks = [], [], []
        pbar = comfy.utils.ProgressBar(image.shape[0])
        with grad_enabled(), _OnDevice(safe_hair_model) as m:
            for i in range(image.shape[0]):
                mm.throw_exception_if_processing_interrupted()
                p = pipeline.preprocess(m, to_uint8(image[i]), framing, crop_scale, fill)
                items.append(p)
                imgs.append(p["img_in"])
                masks.append(p["mask_in"].astype(np.float32))
                pbar.update(1)
        return IO.NodeOutput(items, to_image(imgs), torch.from_numpy(np.stack(masks)))


class SafeHairSampler(IO.ComfyNode):
    @classmethod
    def define_schema(cls):
        return IO.Schema(
            node_id="SafeHairSampler",
            display_name="SAFE-Hair Sampler",
            category="SAFE-Hair",
            description=(
                "Reconstructs the hair strands: one-step decoding of the scalp field, curl synthesis, then test-time "
                "refinement that fits the strands to the hair mask and orientations of the photo, and hair colours sampled "
                "from the photo. About 40 s per image on one GPU."
            ),
            inputs=[
                SafeHairModel.Input("safe_hair_model"),
                SafeHairInput.Input("safe_hair_input"),
                IO.Int.Input("seed", default=0, min=0, max=0xFFFFFFFF, control_after_generate=True,
                             tooltip="Batch item i uses seed + i."),
                IO.Float.Input("curl_gain", default=1.3, min=0.0, max=3.0, step=0.05, round=0.01,
                               tooltip="Curl synthesis strength; 0 turns it off."),
                IO.Boolean.Input("refine", default=True,
                                 tooltip="Test-time refinement (most of the run time). It corrects hair length and volume "
                                         "on real photos; off gives the raw network output."),
                IO.Int.Input("refine_iters", default=500, min=50, max=2000, step=50, advanced=True,
                             tooltip="Refinement iterations."),
            ],
            outputs=[
                SafeHairStrands.Output(display_name="strands"),
                IO.Image.Output(display_name="preview",
                                tooltip="Photo, network output, mask overlap (red: extra, green: match, blue: missing), "
                                        "result from the photo camera, and front, side and back views."),
            ],
        )

    @classmethod
    def execute(cls, safe_hair_model, safe_hair_input, seed, curl_gain, refine, refine_iters) -> IO.NodeOutput:
        results, previews = [], []
        pbar = comfy.utils.ProgressBar(len(safe_hair_input) * 2)
        with grad_enabled(), _OnDevice(safe_hair_model) as m:
            for i, p in enumerate(safe_hair_input):
                mm.throw_exception_if_processing_interrupted()
                s = pipeline.sample(m, p, seed + i, curl_gain, refine, refine_iters,
                                    interrupt=mm.throw_exception_if_processing_interrupted)
                pbar.update(1)
                previews.append(pipeline.preview(m, p, s))
                r = s["meta"].get("refine")
                log.info("SAFE-Hair: %d strands, hair colour #%s%s, %.1fs", s["pts"].shape[0], s["meta"]["hair_color_srgb"],
                         f", silhouette IoU {r['iou_before']:.3f} -> {r['iou_after']:.3f}" if r else "", s["meta"]["seconds"])
                # keep only what export needs, on the CPU
                results.append(dict(pts=s["pts"].float().cpu(), colors=s["colors"].float().cpu(), fol_idx=s["fol_idx"].cpu(),
                                    uv=s["uv"].cpu(), occ=s["occ"].cpu(), desc=s["desc"].cpu(), meta=s["meta"],
                                    infer=s["cfg_infer"]))
                pbar.update(1)
        return IO.NodeOutput(results, to_image(previews))


class SafeHairExport(IO.ComfyNode):
    @classmethod
    def define_schema(cls):
        return IO.Schema(
            node_id="SafeHairExport",
            display_name="SAFE-Hair Export",
            category="SAFE-Hair",
            is_output_node=True,
            description=(
                "Saves the hair as a GLB with per-vertex colours in the output folder. Positions are in metres in the "
                "SAFE-Hair head frame: y up, face towards +z, origin at the centre of the template head."
            ),
            inputs=[
                SafeHairStrands.Input("strands"),
                IO.String.Input("filename_prefix", default="3d/safe_hair"),
                IO.Combo.Input("geometry", options=list(MODES), default="tubes",
                               tooltip="tubes: thin tapered tubes, right from every angle. ribbons: flat double-sided "
                                       "strips, about half the size. lines: 1-pixel lines, smallest."),
                IO.Int.Input("max_strands", default=12000, min=0, max=100000, step=500,
                             tooltip="Keep a random subset of the strands (0 = all, about 24k): the main control over "
                                     "file size."),
                IO.Int.Input("points_per_strand", default=24, min=0, max=64, step=1,
                             tooltip="Resample each strand to this many points (0 = keep the 48 of the model)."),
                IO.Float.Input("root_radius", default=0.25, min=0.01, max=3.0, step=0.01, round=0.001,
                               tooltip="Strand radius (tubes) or half-width (ribbons) at the root, in mm. Use thicker "
                                       "strands when keeping fewer."),
                IO.Float.Input("tip_radius", default=0.08, min=0.0, max=3.0, step=0.01, round=0.001,
                               tooltip="Strand radius or half-width at the tip, in mm."),
                IO.Int.Input("tube_sides", default=3, min=2, max=8, advanced=True, tooltip="Tube cross-section sides."),
                IO.String.Input("color", default="auto",
                                tooltip="auto: per-point colours from the photo; or one sRGB hex colour such as e8bf7d."),
                IO.Combo.Input("also_save", options=list(EXTRA_FORMATS), default="glb only",
                               tooltip="Strand files next to the GLB: npz (all SAFE-Hair data), obj/ply polylines, "
                                       "Cem Yuksel .hair and USC-HairSalon .data."),
            ],
            outputs=[
                IO.File3DGLB.Output(display_name="model_3d", tooltip="First GLB of the batch, for Preview 3D."),
                IO.String.Output(display_name="glb_path", tooltip="Absolute paths of the GLB files, one per line."),
            ],
        )

    @classmethod
    def execute(cls, strands, filename_prefix, geometry, max_strands, points_per_strand, root_radius, tip_radius,
                tube_sides, color, also_save) -> IO.NodeOutput:
        out_dir = folder_paths.get_output_directory()
        full_dir, filename, counter, subfolder, _ = folder_paths.get_save_image_path(filename_prefix, out_dir)
        results, paths = [], []
        for s in strands:
            base = os.path.join(full_dir, f"{filename}_{counter:05}_")
            meta = s["meta"]
            data, st = strands_to_glb(s["pts"].numpy(), s["colors"].numpy(), geometry, tube_sides, root_radius, tip_radius,
                                      max_strands, points_per_strand, color, seed=int(meta.get("seed", 0)),
                                      extras={"safe_hair": {k: meta[k] for k in ("hair_color_srgb", "seed", "checkpoint") if k in meta}})
            with open(base + ".glb", "wb") as f:
                f.write(data)
            log.info("SAFE-Hair: %d strands x %d points, %s: %d vertices, %d %s, %.1f MB -> %s", st["strands"], st["points"],
                     geometry, st["vertices"], st["primitives"], st["kind"], st["bytes"] / 1e6, base + ".glb")
            formats = EXTRA_FORMATS[also_save]
            if formats:
                from .safe_hair.export import export_asset
                inf = s["infer"]
                export_asset(base, s["pts"], s["fol_idx"], s["uv"], s["occ"], s["desc"], int(inf["n_guides"]),
                             float(inf["guide_alpha"]), float(inf["guide_beta"]), formats=formats, meta=meta,
                             colors=s["colors"])
            results.append(UI.SavedResult(os.path.basename(base) + ".glb", subfolder, IO.FolderType.output))
            paths.append(base + ".glb")
            counter += 1
        return IO.NodeOutput(Types.File3D(paths[0]), "\n".join(paths), ui=UI.Saved3DModels(results))


NODES = [SafeHairLoadModel, SafeHairPreprocess, SafeHairSampler, SafeHairExport]
