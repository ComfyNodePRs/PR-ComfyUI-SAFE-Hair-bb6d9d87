"""ComfyUI-SAFE-Hair: single-image 3D strand hair reconstruction (SAFE-Hair, NeurIPS 2026), exported as coloured GLB.

Model files live in models/safe_hair (registered as the "safe_hair" model folder).
"""
import os

import folder_paths
from comfy_api.latest import ComfyExtension, IO
from typing_extensions import override

try:
    _dir = os.path.join(folder_paths.models_dir, "safe_hair")
    os.makedirs(_dir, exist_ok=True)
    folder_paths.add_model_folder_path("safe_hair", _dir, is_default=True)
except Exception:  # a read-only models directory is not a reason to fail the import
    pass

from .nodes import NODES


class SafeHairExtension(ComfyExtension):
    @override
    async def get_node_list(self) -> list[type[IO.ComfyNode]]:
        return NODES


async def comfy_entrypoint() -> SafeHairExtension:
    return SafeHairExtension()
