# ComfyUI-SAFE-Hair

ComfyUI nodes for [SAFE-Hair](https://safe-hair.github.io/) (NeurIPS 2026): 3D strand hair from a single image,
with hair colours sampled from the photo, exported as a GLB.

## Nodes

| node | does |
| :-- | :-- |
| **SAFE-Hair Load Model** | Loads the model from `models/safe_hair/`, downloading what is missing (see below). `offload_to_cpu` frees ~2 GB of VRAM between runs. |
| **SAFE-Hair Preprocess Image** | Finds the face, also a small face in a full-body shot, and crops a head-and-shoulders portrait when needed (`framing`: auto / portrait crop / full image, `crop_scale` in face widths). Then segments the hair, fits the template head and camera to the face landmarks and reframes the portrait like the training images. Outputs the network input and the hair mask for inspection. |
| **SAFE-Hair Sampler** | One-step decoding of the scalp field, curl synthesis (`curl_gain`), test-time refinement against the hair mask and orientations of the photo (`refine`), and per-point hair colours. About 25-40 s per image. Its preview shows: photo, raw network output, mask overlap (red: extra, green: match, blue: missing), the result from the photo camera, and front / side / back views. |
| **SAFE-Hair Export** | Writes a GLB with per-vertex colours to `output/` and returns it for **Preview 3D (Advanced)** / **Save 3D Model**. Geometry: `tubes` (default), `ribbons` (flat double-sided strips) or `lines`. `max_strands` and `points_per_strand` control the size (all ~24k strands as tubes is ~190 MB; the defaults give ~45 MB). `color` = `auto` or an sRGB hex. `also_save` adds the SAFE-Hair `.npz` and `.obj/.ply/.hair/.data` strand files. |

An example workflow is in `example_workflows/`: drag the JSON onto the ComfyUI canvas
(Load Image → the four nodes → Preview 3D (Advanced), plus image previews).

## Model files

Everything lives in `ComfyUI/models/safe_hair/` and is fetched by the Load Model node on first use:

| file | source |
| :-- | :-- |
| `safehair_hair20k.pt`, `curl_bank.npz` | [WANGAndyYucheng/SAFE-Hair](https://huggingface.co/WANGAndyYucheng/SAFE-Hair) |
| `usc_template.npz` (+ `_landmarks.npz`) | built once from the [USC-HairSalon](https://huliwenkidkid.github.io/liwenhu.github.io/) head: a 3.5 GB download, deleted after the build (a few minutes) |
| `face-parsing/` | [jonathandinu/face-parsing](https://huggingface.co/jonathandinu/face-parsing) |
| `face_landmarker.task` | MediaPipe face landmarker |

DINOv2 needs no download: its model code is bundled in `dinov2/` (from
[facebookresearch/dinov2](https://github.com/facebookresearch/dinov2), Apache-2.0), and the released checkpoint stores
the fine-tuned backbone. SAFE-Hair itself loads DINOv2 through `torch.hub`, which needs github.com even with the
weights at hand.

If you already built `usc_template.npz` with `SAFE-Hair/scripts/build_template.py`, copy it here to skip the USC download.

## Output frame

Positions are in metres in the SAFE-Hair head frame: y up, face towards +z, origin at the centre of the template
(USC-HairSalon) head. To put the hair on your own character, move and scale it onto the character's head.

## Notes

- The model is trained on realistic hairstyles; stylised (anime) hair comes out as a plausible realistic interpretation,
  and separate elements such as a braided ponytail are not reproduced exactly.
- Requirements are listed in `requirements.txt`; the ComfyUI environment usually has all of them.
- `safe_hair/` is a copy of the SAFE-Hair inference code (Apache-2.0, see the SAFE-Hair repository) and `dinov2/` the
  DINOv2 model code (Apache-2.0, `dinov2/LICENSE`). The released
  checkpoint and the USC-HairSalon data are for non-commercial research use.
