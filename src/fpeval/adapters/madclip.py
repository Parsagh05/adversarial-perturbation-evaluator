"""MadCLIP few-shot adapters (MICCAI 2025), native 240 and 518.

The repository (mahshid1998/MadCLIP) is medical only; its released weights are for six
medical datasets at 16 shots. train_pipeline/train_madclip.sh trains one model per
MVTec AD / VisA category with the official train.py at its defaults (k = 4):
  <checkpoint_root>/<dataset>_<category>{,_last}.pth
  <checkpoint_root>/fewshot_k4_shots.json             the shots
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from . import _mvfa
from .base import ModelAdapter, register_adapter

CHECKPOINTS = ("best", "last")
# test.py's min-max: (x - min) / (1e-4 + max - min).
EPS = 1e-4


@register_adapter("madclip_fewshot")
class MadCLIPFewShotAdapter(ModelAdapter):
    """Inference of the official test.py at its defaults, one model per category.

    OpenAI CLIP ViT-L/14@336 at --img_size 240, MFCFC adapters (a normal and an abnormal
    branch) at layers 6/12/18/24, learnable prompts for both states (text_mood
    learnable_all, 8 context tokens, class name in REAL_NAME), contrast on, sigmoid
    loss, mean decision, under autocast. Per layer, sync_AS upsamples the 2-channel
    segmentation logits bilinearly (align_corners=True) and applies a softmax; the map
    is 0.5 * (1 - normal) + 0.5 * abnormal, summed over the layers, min-max scaled
    (+1e-4), and the image score is the maximum of that map (segmentation datasets; the
    detection head only scores datasets without masks). No blur.

    Few-shot here means 4 normal and 4 abnormal shots with masks (its published
    setting; every other few-shot model here sees normal references only). The
    abnormal shots come from the test defects and are left out of the test set
    (``excluded_images``). The min-max of the official test runs over the category's
    test set; here it is fitted on the clean predictions of the category, so an
    attacked image is scaled exactly as its clean version. The checkpoint the official
    rule keeps has the best test AUC + pAUC (selection on the test split);
    ``checkpoint="last"`` loads the last epoch instead.
    """

    name = "madclip_fewshot"

    def __init__(
        self,
        *,
        repository: str,
        target_dataset: str,
        checkpoint_root: str,
        k_shot: int = _mvfa.K_SHOT,
        checkpoint: str = "best",
        download_root: str | None = None,
        device: str = "cuda",
        image_size: int = 518,
        model_image_size: int = _mvfa.NATIVE_IMAGE_SIZE,
    ) -> None:
        target = target_dataset.strip().lower()
        if target not in ("mvtec", "visa"):
            raise ValueError("MadCLIP target_dataset must be 'mvtec' or 'visa'")
        if int(k_shot) != _mvfa.K_SHOT:
            raise ValueError(f"MadCLIP weights exist for k = {_mvfa.K_SHOT} only")
        if checkpoint not in CHECKPOINTS:
            raise ValueError(f"MadCLIP checkpoint must be one of {CHECKPOINTS}")
        self.target = target
        self.device = torch.device(device)
        self.image_size = int(image_size)
        self.model_image_size = int(model_image_size)
        self.checkpoint = checkpoint
        self.checkpoint_dir = Path(checkpoint_root).expanduser().resolve()
        self._excluded = _mvfa.held_out_shots(self.checkpoint_dir, target, k_shot)

        clip_module, adapter_module, prompt_module, loss_module = _mvfa.import_repository(
            repository, ("CLIP/clip.py", "CLIP/adapter_shared.py", "Prompt/promptChooser.py", "loss.py"),
            ("CLIP.clip", "CLIP.adapter_shared", "Prompt.promptChooser", "loss"))
        backbone_path = _mvfa.use_verified_backbone(clip_module, download_root)
        # train.py / test.py defaults.
        self._args = SimpleNamespace(
            img_size=self.model_image_size, features_list=list(_mvfa.FEATURES), visionA="MFCFC",
            contrast_mood="yes", text_mood="learnable_all", loss_type="sigmoid", dec_type="mean",
            learning_rate=0.001, obj=None)
        clip_model = clip_module.create_model(
            model_name=_mvfa.BACKBONE, img_size=self.model_image_size, device=self.device,
            pretrained="openai", require_pretrained=True)
        clip_model.to(self.device).eval()
        self._clip = clip_model
        self._model = adapter_module.CLIP_Inplanted(self._args, clip_model=clip_model).to(self.device)
        self._model.eval()
        self._loss = loss_module.Loss_detection(args=self._args, device=self.device, loss_type="sigmoid",
                                                dec_type="mean", lr=0.001)
        self._prompts = prompt_module
        self._states: dict[str, tuple[dict, torch.Tensor]] = {}
        self._active: str | None = None
        self._runtime_metadata = {
            "adapter": self.name,
            "official_entrypoint_defaults": "MadCLIP/test.py",
            "target_dataset": target,
            "backbone": _mvfa.BACKBONE,
            "pretrained": "openai",
            "model_image_size": self.model_image_size,
            "cohort_image_size": self.image_size,
            "features": list(_mvfa.FEATURES),
            "input_normalization": "none ([0, 1], as the official ToTensor input)",
            "map": "sum over layers of 0.5 * (1 - normal) + 0.5 * abnormal; no blur",
            "image_score": "max of the min-max scaled map",
            "min_max": "fitted on clean predictions, per category (+1e-4)",
            "k_shot": int(k_shot),
            "shots": "k normal (training split) + k abnormal with masks (test defects, held out)",
            "excluded_test_images": len(self._excluded),
            "checkpoint_dir": str(self.checkpoint_dir),
            "checkpoint": checkpoint,
            "checkpoint_selection": ("best test AUC + pAUC (official rule, selected on the test split)"
                                     if checkpoint == "best" else "last epoch, no selection"),
            "clip_backbone": str(backbone_path),
            "clip_backbone_sha256": _mvfa.CLIP_BACKBONE_SHA256,
        }

    def excluded_images(self) -> tuple[str, ...]:
        return self._excluded

    def _activate(self, category: str) -> torch.Tensor:
        """Load the category's adapters and prompts as test.py does; return its text features."""
        name = f"{self.target}_{category}"
        if name not in self._states:
            suffix = "_last" if self.checkpoint == "last" else ""
            path = self.checkpoint_dir / f"{name}{suffix}.pth"
            if not path.is_file():
                raise FileNotFoundError(
                    f"MadCLIP checkpoint not found: {path}. Train it with train_pipeline/train_madclip.sh.")
            state = torch.load(str(path), map_location="cpu")
            # The prompts name the class through REAL_NAME, which lists the medical
            # classes only; train_pipeline adds each category the same way.
            self._prompts.REAL_NAME[name] = category.replace("_", " ")
            self._args.obj = name
            chooser = self._prompts.PromptChooser(self._clip, self._args, self.device)
            chooser.prompt_maker_normal.load_state_dict(state["prompt_maker_normal"])
            chooser.prompt_maker_abnormal.load_state_dict(state["prompt_maker_abnormal"])
            with torch.no_grad():
                text = chooser().detach()
            adapters = {key: state[key] for key in ("normal_det_adapters", "abnormal_det_adapters")}
            self._states[name] = (adapters, text)
            del chooser
        adapters, text = self._states[name]
        if self._active != name:
            self._model.normal_det_adapters.load_state_dict(adapters["normal_det_adapters"])
            self._model.abnormal_det_adapters.load_state_dict(adapters["abnormal_det_adapters"])
            self._active = name
        return text

    def predict(self, images: torch.Tensor, categories: Sequence[str]) -> tuple[np.ndarray, np.ndarray]:
        if len(categories) != len(images):
            raise ValueError("One category is required for every MadCLIP image")
        images = _mvfa.to_model_input(images, self.model_image_size, self.device)
        maps = np.empty((len(images), self.model_image_size, self.model_image_size), dtype=np.float32)
        for category, selected in _mvfa.groups(categories, True).items():
            text = self._activate(category)
            index = np.flatnonzero(selected)
            with torch.inference_mode(), _mvfa.autocast(self.device):
                _, _, segmentation = self._model(images[torch.as_tensor(index, device=images.device)], text)
                total = 0
                for logits in segmentation:
                    probabilities = self._loss.sync_AS(logits)
                    total = total + 0.5 * (1 - probabilities[:, 0]) + 0.5 * probabilities[:, 1]
            maps[index] = total.float().cpu().numpy()
        # The score is the maximum of the scaled map (postprocess_image_scores); the
        # raw maximum is returned so an unscaled run still ranks images the same way.
        return maps.reshape(len(maps), -1).max(axis=1), maps

    # ------------------------------------------------- clean-fitted min-max
    def postprocess_anomaly_maps(self, maps: np.ndarray, categories: Sequence[str]) -> np.ndarray:
        return self.postprocess_anomaly_maps_with_reference(
            maps, categories, reference_maps=maps, reference_categories=categories)

    def postprocess_anomaly_maps_with_reference(self, maps, categories, *, reference_maps,
                                                reference_categories):
        return _mvfa.min_max(maps, categories, reference_maps, reference_categories,
                             per_category=True, eps=EPS)

    def postprocess_image_scores(self, scores, map_mins, map_maxs, categories, *, maps=None):
        if maps is None:
            raise ValueError("MadCLIP scores are the maximum of the scaled map; maps are required")
        return np.asarray(maps, dtype=np.float32).reshape(len(maps), -1).max(axis=1)

    def postprocess_image_scores_with_reference(self, scores, map_mins, map_maxs, categories, *,
                                                reference_scores, reference_map_mins,
                                                reference_map_maxs, reference_categories,
                                                maps=None, reference_maps=None):
        # ``maps`` are already scaled with the clean reference of their category.
        return self.postprocess_image_scores(scores, map_mins, map_maxs, categories, maps=maps)

    def runtime_metadata(self) -> dict[str, object]:
        return dict(self._runtime_metadata)

    def close(self) -> None:
        for name in ("_model", "_clip", "_loss", "_states"):
            if hasattr(self, name):
                delattr(self, name)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


@register_adapter("madclip_fewshot_518")
class MadCLIPFewShot518Adapter(MadCLIPFewShotAdapter):
    """The 518 variant: the same checkpoints, run at 518 pixels instead of the native 240.

    The perturbation is made at 518 pixels, so at 240 the model downsamples it with the
    image. create_model(img_size=518) resizes the position embeddings itself (37 x 37
    patches of 14) and sync_AS upsamples to --img_size; the adapters and prompts act per
    token or on text, so the weights apply unchanged. MadCLIP applies no blur.
    """

    name = "madclip_fewshot_518"

    # k_shot is spelled out: regime() reads the constructor's parameter names.
    def __init__(self, *, k_shot: int = _mvfa.K_SHOT, model_image_size: int = 518, **kwargs: object) -> None:
        super().__init__(k_shot=k_shot, model_image_size=model_image_size, **kwargs)
        self._runtime_metadata["resolution_variant"] = (
            f"{self.model_image_size} px instead of the native {_mvfa.NATIVE_IMAGE_SIZE}; "
            "position embeddings resized by the official create_model")
