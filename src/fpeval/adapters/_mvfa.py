"""Shared pieces of the IQE-CLIP and MadCLIP adapters.

Both repositories are medical (built on MVFA's code): no MVTec AD / VisA support, no
weights. train_pipeline/train_iqeclip.sh and train_madclip.sh train them with the
official scripts at their defaults; these helpers load the results the same way.
"""

from __future__ import annotations

from collections.abc import Sequence
import importlib
import json
from pathlib import Path
import sys

import numpy as np
import torch
import torch.nn.functional as F

from .aaclip import CLIP_BACKBONE_SHA256, _sha256, resolve_clip_backbone

# Both repos train and test at --img_size 240 with OpenAI ViT-L/14@336.
NATIVE_IMAGE_SIZE = 240
BACKBONE = "ViT-L-14-336"
FEATURES = (6, 12, 18, 24)
K_SHOT = 4
SHOTS_FILE = "fewshot_k4_shots.json"
# Top-level names both checkouts use; a module of the other checkout (or of AA-CLIP's,
# which also has CLIP/ and utils) must not be reused.
_MODULE_ROOTS = ("CLIP", "Prompt", "dataset", "loss", "utils", "industrial_classes")


def import_repository(repository: str | Path, required: Sequence[str], modules: Sequence[str]):
    root = Path(repository).expanduser().resolve()
    missing = [name for name in required if not (root / name).is_file()]
    if missing:
        raise FileNotFoundError(f"Official repository is incomplete at {root}; missing {missing}")
    root_text = str(root)
    if root_text in sys.path:
        sys.path.remove(root_text)
    sys.path.insert(0, root_text)
    importlib.invalidate_caches()
    for name in list(sys.modules):
        if name.split(".")[0] not in _MODULE_ROOTS:
            continue
        module_path = str(getattr(sys.modules.get(name), "__file__", "") or "")
        if not module_path.startswith(root_text):
            sys.modules.pop(name, None)
    return [importlib.import_module(name) for name in modules]


def use_verified_backbone(clip_module, download_root: str | None) -> Path:
    """CLIP/clip.py reads CLIP/ckpt/ViT-L-14-336px.pt (README); point it at a verified copy."""
    registry = getattr(clip_module, "_MODEL_CKPT_PATHS", None)
    if not isinstance(registry, dict):
        raise RuntimeError("The official CLIP checkpoint registry (_MODEL_CKPT_PATHS) is missing")
    bundled = Path(registry.get(BACKBONE, ""))
    path = (bundled.resolve() if bundled.is_file() and _sha256(bundled) == CLIP_BACKBONE_SHA256
            else resolve_clip_backbone(download_root))
    registry[BACKBONE] = path
    return path


def to_model_input(images: torch.Tensor, size: int, device: torch.device) -> torch.Tensor:
    """The repos feed ToTensor() output, [0, 1] and not mean/std normalized, resized
    bicubically to --img_size (PIL, which clips to the pixel range)."""
    if images.ndim != 4 or images.shape[1] != 3:
        raise ValueError("Expected images with shape [B,3,H,W]")
    if images.shape[-2:] != (size, size):
        images = F.interpolate(images, size=(size, size), mode="bicubic",
                               align_corners=False, antialias=True).clamp(0.0, 1.0)
    return images.to(device)


def autocast(device: torch.device):
    """The official test loops run under torch.cuda.amp.autocast()."""
    return torch.autocast("cuda", dtype=torch.float16, enabled=device.type == "cuda")


def groups(categories: Sequence[str], per_category: bool) -> dict[object, np.ndarray]:
    labels = np.asarray(categories)
    if not per_category:
        return {None: np.ones(len(labels), dtype=bool)}
    return {category: labels == category for category in dict.fromkeys(categories)}


def min_max(values: np.ndarray, categories: Sequence[str], reference: np.ndarray,
            reference_categories: Sequence[str], *, per_category: bool, eps: float) -> np.ndarray:
    """The repos' min-max over the test set, fitted on clean images only.

    Official: x' = (x - min) / (max - min + eps) over every map (or score) of the test
    split they score at once - a dataset in zero-shot, one category in few-shot. Here
    min and max come from the clean predictions of the same group, so an attacked image
    is scaled exactly as its clean version and never depends on other attacked images.
    """
    result = np.asarray(values, dtype=np.float32).copy()
    reference = np.asarray(reference, dtype=np.float32)
    reference_groups = groups(reference_categories, per_category)
    for key, selected in groups(categories, per_category).items():
        if key not in reference_groups or not reference_groups[key].any():
            raise ValueError(f"No clean reference predictions for {key!r}")
        chosen = reference[reference_groups[key]]
        low, high = float(chosen.min()), float(chosen.max())
        if eps == 0.0 and high == low:  # utils.normalize returns zeros then
            result[selected] = 0.0
            continue
        result[selected] = (result[selected] - low) / (high - low + eps)
    return result


def held_out_shots(checkpoint_dir: Path, target_dataset: str, k_shot: int) -> tuple[str, ...]:
    """The abnormal shots the few-shot models were trained on, relative to the dataset root.

    prepare_iqe_madclip_data.py took them from the test defects and removed them from
    the training repos' test sets; the evaluator has to remove them as well.
    """
    path = checkpoint_dir / SHOTS_FILE
    if not path.is_file():
        raise FileNotFoundError(f"{path} is missing; train_pipeline writes it next to the checkpoints")
    payload = json.loads(path.read_text(encoding="utf-8"))
    if int(payload["k_shot"]) != int(k_shot):
        raise ValueError(f"{path} holds {payload['k_shot']}-shot selections, not {k_shot}")
    shots = payload["shots"][target_dataset]
    return tuple(sorted(item for entry in shots.values() for item in entry["abnormal"]))
