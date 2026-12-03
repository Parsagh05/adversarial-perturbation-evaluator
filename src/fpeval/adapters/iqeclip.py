"""IQE-CLIP adapters (arXiv 2506.10730): zero-shot and few-shot, native 240 and 518.

The repository (hongh0/IQE-CLIP) is medical only and releases no weights;
train_pipeline/train_iqeclip.sh trains both settings on MVTec AD / VisA with the
official train_zero.py / train_few.py at their defaults:
  <checkpoint_root>/zero/{MVTec,VisA}{,_last}.pth          MVTec.pth = trained on VisA
  <checkpoint_root>/few/<dataset>_<category>_4{,_last}.pth  one per category
  <checkpoint_root>/few/fewshot_k4_shots.json                the shots
"""

from __future__ import annotations

from collections.abc import Sequence
import inspect
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter
import torch
import torch.nn.functional as F

from . import _mvfa
from .base import ModelAdapter, register_adapter

ZERO_SHOT_NAMES = {"mvtec": "MVTec", "visa": "VisA"}
# test_*.py: normalize(gaussian_filter(0.2 * raw + 0.8 * new, sigma=8, axes=(1, 2))).
RAW_WEIGHT = 0.2
SIGMA = 8.0
CHECKPOINTS = ("best", "last")


def accept_in_channel(iqe_module) -> None:
    """Fix an upstream crash without changing the model.

    IQE_CLIP.__init__ builds ``Linear1(..., k=2, in_channel=1)``, but the published
    Linear1 takes no ``in_channel`` (it always builds ``Conv1d(1, k, 3)``), so the
    model cannot be constructed as published. Accepting ``in_channel`` and requiring
    it to be the 1 Linear1 hard-codes leaves every layer and weight name as they are.
    """
    linear1 = iqe_module.Linear1
    if "in_channel" in inspect.signature(linear1.__init__).parameters:
        return
    # Wrapped in place: Linear1.__init__ calls super(Linear1, self), so a subclass
    # bound to the same name would recurse.
    published = linear1.__init__

    def __init__(self, dim_in, dim_mid, dim_out, k=5, in_channel=1):
        if in_channel != 1:
            raise ValueError("IQE-CLIP's Linear1 is built for one input channel")
        published(self, dim_in, dim_mid, dim_out, k=k)

    linear1.__init__ = __init__


class _IQECLIPBase(ModelAdapter):
    """Inference of the official test_zero.py / test_few.py at their defaults.

    OpenAI CLIP ViT-L/14@336 at --img_size 240, features 6/12/18/24, prompt_len 2,
    deep_prompt_len 1, total_d_layer_len 11, use_global on, IQM config
    config/config_iqm.json, under autocast. Per layer, a raw branch (learned text
    prompts against the linearly projected patch tokens, times exp(prompt_temp)) and a
    query branch (the IQM queries); each gives a 2-class softmax map, bilinearly
    upsampled (align_corners=True). The maps are averaged over layers per branch; the
    pixel map is gaussian_filter(0.2 * raw + 0.8 * new, sigma 8) and min-max scaled.

    The min-max of the official test runs over the whole test split; here it is fitted
    on the clean predictions (a dataset in zero-shot, a category in few-shot), so an
    attacked image is scaled exactly as its clean version. The checkpoint the official
    rule keeps is the one with the best test AUC + pAUC (selection on the test split);
    ``checkpoint="last"`` loads the last epoch instead.
    """

    few_shot = False

    def __init__(
        self,
        *,
        repository: str,
        target_dataset: str,
        checkpoint_root: str,
        checkpoint: str = "best",
        download_root: str | None = None,
        device: str = "cuda",
        image_size: int = 518,
        model_image_size: int = _mvfa.NATIVE_IMAGE_SIZE,
    ) -> None:
        target = target_dataset.strip().lower()
        if target not in ZERO_SHOT_NAMES:
            raise ValueError("IQE-CLIP target_dataset must be 'mvtec' or 'visa'")
        if checkpoint not in CHECKPOINTS:
            raise ValueError(f"IQE-CLIP checkpoint must be one of {CHECKPOINTS}")
        self.target = target
        self.device = torch.device(device)
        self.image_size = int(image_size)
        self.model_image_size = int(model_image_size)
        # The blur covers the same share of the image at any size (sigma 8 at 240).
        self.sigma = SIGMA * self.model_image_size / _mvfa.NATIVE_IMAGE_SIZE
        self.checkpoint = checkpoint
        self.checkpoint_dir = Path(checkpoint_root).expanduser().resolve() / (
            "few" if self.few_shot else "zero")

        root = Path(repository).expanduser().resolve()
        clip_module, iqe_module, utils_module = _mvfa.import_repository(
            root, ("CLIP/clip.py", "CLIP/iqeclip.py", "utils.py", "config/config_iqm.json"),
            ("CLIP.clip", "CLIP.iqeclip", "utils"))
        accept_in_channel(iqe_module)
        backbone_path = _mvfa.use_verified_backbone(clip_module, download_root)
        configs = json.loads((root / "CLIP" / "model_configs" / f"{_mvfa.BACKBONE}.json").read_text())
        clip_model = clip_module.create_model(
            model_name=_mvfa.BACKBONE, img_size=self.model_image_size, device=self.device,
            pretrained="openai", require_pretrained=True, deep_prompt_len=1, total_d_layer_len=11,
        ).to(self.device)
        clip_model.eval()
        model = iqe_module.IQE_CLIP(
            clip_model, features_list=list(_mvfa.FEATURES), model_configs=configs, prompt_len=2,
            iqm_config=str(root / "config" / "config_iqm.json"), query_vison=True,
        ).to(self.device)
        model.eval().requires_grad_(False)
        self._model = model
        self._load_stages = utils_module._load_stages
        self._states: dict[str, dict] = {}
        self._active: str | None = None
        if not self.few_shot:
            self._activate(ZERO_SHOT_NAMES[target])
        self._runtime_metadata = {
            "adapter": self.name,
            "official_entrypoint_defaults": "IQE-CLIP/test_few.py" if self.few_shot else "IQE-CLIP/test_zero.py",
            "target_dataset": target,
            "backbone": _mvfa.BACKBONE,
            "pretrained": "openai",
            "model_image_size": self.model_image_size,
            "cohort_image_size": self.image_size,
            "features": list(_mvfa.FEATURES),
            "input_normalization": "none ([0, 1], as the official ToTensor input)",
            "map": f"gaussian({RAW_WEIGHT} * raw + {1 - RAW_WEIGHT} * new, sigma {self.sigma:g})",
            "map_sigma_native": SIGMA,
            "gaussian_applied_inside_adapter": True,
            "min_max": "fitted on clean predictions, " + ("per category" if self.few_shot else "per dataset"),
            "checkpoint_dir": str(self.checkpoint_dir),
            "checkpoint": checkpoint,
            "checkpoint_selection": ("best test AUC + pAUC (official rule, selected on the test split)"
                                     if checkpoint == "best" else "last epoch, no selection"),
            "clip_backbone": str(backbone_path),
            "clip_backbone_sha256": _mvfa.CLIP_BACKBONE_SHA256,
            "upstream_fix": "Linear1 accepts in_channel=1 (IQE_CLIP passes it; the model is unchanged)",
        }

    # --------------------------------------------------------------- weights
    def _checkpoint_path(self, name: str) -> Path:
        suffix = "_last" if self.checkpoint == "last" else ""
        path = self.checkpoint_dir / f"{name}{suffix}.pth"
        if not path.is_file():
            raise FileNotFoundError(
                f"IQE-CLIP checkpoint not found: {path}. IQE-CLIP releases no weights; "
                "train them with train_pipeline/train_iqeclip.sh.")
        return path

    def _activate(self, name: str) -> None:
        """Load the trained parts as test_*.py does (strict=False where it is)."""
        if self._active == name:
            return
        if name not in self._states:
            self._states[name] = torch.load(str(self._checkpoint_path(name)), map_location="cpu")
        state = self._states[name]
        model = self._model
        for module, key, strict in ((model.trainable_layer, "trainable_linearlayer", False),
                                    (model.New_Lan_Embed, "New_Lan_Embed", True),
                                    (model.iqm, "iqm", False),
                                    (model.query_linear, "query_linear", True)):
            result = module.load_state_dict(state[key], strict=strict)
            if result.missing_keys:  # strict=False must still fill every weight
                raise ValueError(f"IQE-CLIP {name}: {key} lacks {result.missing_keys[:5]}")
        model.query_tokens.data.copy_(state["query_tokens"].to(model.query_tokens.device))
        # _load_stages assigns (m.data = ...) rather than copies, so the prompt tensors must
        # already be on the model's device, as test_*.py has them (torch.load(map_location=device)).
        device = model.query_tokens.device
        self._load_stages(model.clip, {k: v.to(device) if torch.is_tensor(v) else v
                                       for k, v in state.items()}, "prompt")
        self._active = name

    # --------------------------------------------------------------- forward
    def _branches(self, images: torch.Tensor):
        """Per-image patch scores and layer-averaged maps of both branches (test_*.py)."""
        model, size = self._model, self.model_image_size
        features = list(_mvfa.FEATURES)
        with torch.inference_mode(), _mvfa.autocast(self.device):
            image_features, patch_tokens, _ = model.clip.encode_image(images, features, return_x=True)
            query_tokens = model.get_query(image_features, use_global=True)
            class_token = model.New_Lan_Embed.before_extract_feat(
                patch_tokens, image_features.clone(), use_global=True)
            text = model.prompt_pre.forward_ensemble(model.clip, class_token, self.device).permute(0, 2, 1)
            projected = model.trainable_layer(patch_tokens)
            outputs = {}
            for branch in ("new", "raw"):
                score, maps = 0, []
                for layer in range(len(projected)):
                    dense = projected[layer].clone()
                    if branch == "new":
                        query = model.iqm(query_embeds=query_tokens, encoder_hidden_states=dense,
                                          text_encoder_hidden_states=text.permute(0, 2, 1))[0]
                        dense = dense / dense.norm(dim=-1, keepdim=True)
                        query = query / query.norm(dim=-1, keepdim=True)
                        logits = dense @ query.permute(0, 2, 1)
                    else:
                        dense = dense / dense.norm(dim=-1, keepdim=True)
                        logits = model.New_Lan_Embed.prompt_temp.exp() * dense @ text
                    score = score + torch.softmax(logits, dim=-1)[:, :, 1].mean(dim=-1)
                    batch, length, _ = logits.shape
                    side = int(np.sqrt(length))
                    upsampled = F.interpolate(logits.permute(0, 2, 1).view(batch, 2, side, side),
                                              size=size, mode="bilinear", align_corners=True)
                    maps.append(torch.softmax(upsampled, dim=1)[:, 1].float().cpu().numpy())
                outputs[branch] = (score.float().cpu().numpy(), np.mean(maps, axis=0))
        return outputs

    def _score(self, outputs) -> np.ndarray:
        raise NotImplementedError

    def predict(self, images: torch.Tensor, categories: Sequence[str]) -> tuple[np.ndarray, np.ndarray]:
        if len(categories) != len(images):
            raise ValueError("One category is required for every IQE-CLIP image")
        images = _mvfa.to_model_input(images, self.model_image_size, self.device)
        scores = np.empty(len(images), dtype=np.float32)
        maps = np.empty((len(images), self.model_image_size, self.model_image_size), dtype=np.float32)
        for category, selected in _mvfa.groups(categories, self.few_shot).items():
            if self.few_shot:
                self._activate(f"{self.target}_{category}_{_mvfa.K_SHOT}")
            index = np.flatnonzero(selected)
            outputs = self._branches(images[torch.as_tensor(index, device=images.device)])
            blend = RAW_WEIGHT * outputs["raw"][1] + (1 - RAW_WEIGHT) * outputs["new"][1]
            maps[index] = gaussian_filter(blend, sigma=self.sigma, axes=(1, 2))
            scores[index] = self._score(outputs)
        return scores, maps

    # ------------------------------------------------- clean-fitted min-max
    def postprocess_anomaly_maps(self, maps: np.ndarray, categories: Sequence[str]) -> np.ndarray:
        return self.postprocess_anomaly_maps_with_reference(
            maps, categories, reference_maps=maps, reference_categories=categories)

    def postprocess_anomaly_maps_with_reference(self, maps, categories, *, reference_maps,
                                                reference_categories):
        return _mvfa.min_max(maps, categories, reference_maps, reference_categories,
                             per_category=self.few_shot, eps=0.0)

    def postprocess_image_scores(self, scores, map_mins, map_maxs, categories, *, maps=None):
        return _mvfa.min_max(scores, categories, scores, categories, per_category=self.few_shot, eps=0.0)

    def postprocess_image_scores_with_reference(self, scores, map_mins, map_maxs, categories, *,
                                                reference_scores, reference_map_mins,
                                                reference_map_maxs, reference_categories,
                                                maps=None, reference_maps=None):
        return _mvfa.min_max(scores, categories, reference_scores, reference_categories,
                             per_category=self.few_shot, eps=0.0)

    def runtime_metadata(self) -> dict[str, object]:
        return dict(self._runtime_metadata)

    def close(self) -> None:
        for name in ("_model", "_states"):
            if hasattr(self, name):
                delattr(self, name)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


@register_adapter("iqeclip")
class IQECLIPAdapter(_IQECLIPBase):
    """IQE-CLIP zero-shot: the model scoring a dataset was trained on the other one
    (train_zero.py trains on every class but the target)."""

    name = "iqeclip"

    def _score(self, outputs) -> np.ndarray:
        # test_zero.py: per layer the mean abnormal patch probability, summed over
        # layers, of both branches.
        return outputs["new"][0] + outputs["raw"][0]


@register_adapter("iqeclip_fewshot")
class IQECLIPFewShotAdapter(_IQECLIPBase):
    """IQE-CLIP few-shot (k = 4): one model per category, trained on 4 normal and 4
    abnormal shots with masks (its published setting; every other few-shot model here
    sees normal references only). The 4 abnormal shots come from the test defects, so
    they are left out of the test set (``excluded_images``)."""

    name = "iqeclip_fewshot"
    few_shot = True

    def __init__(self, *, k_shot: int = _mvfa.K_SHOT, **kwargs: object) -> None:
        if int(k_shot) != _mvfa.K_SHOT:
            raise ValueError(f"IQE-CLIP few-shot weights exist for k = {_mvfa.K_SHOT} only")
        super().__init__(**kwargs)
        self._excluded = _mvfa.held_out_shots(self.checkpoint_dir, self.target, k_shot)
        self._runtime_metadata.update({
            "k_shot": int(k_shot),
            "shots": "k normal (training split) + k abnormal with masks (test defects, held out)",
            "excluded_test_images": len(self._excluded),
        })

    def excluded_images(self) -> tuple[str, ...]:
        return self._excluded

    def _score(self, outputs) -> np.ndarray:
        # test_few.py: mean of the layer-averaged maps of both branches.
        return (outputs["raw"][1].reshape(len(outputs["raw"][1]), -1).mean(axis=1)
                + outputs["new"][1].reshape(len(outputs["new"][1]), -1).mean(axis=1))


class _At518:
    """The 518 variant: the same checkpoint, run at 518 pixels instead of the native 240.

    The perturbation is made at 518 pixels, so at 240 the model downsamples it with the
    image. create_model(img_size=518) resizes the position embeddings itself (37 x 37
    patches of 14); every trained part acts per token or on text, so the weights apply
    unchanged. The map blur scales with the size (sigma 8 at 240 is 17.3 at 518).
    """

    def __init__(self, *, model_image_size: int = 518, **kwargs: object) -> None:
        super().__init__(model_image_size=model_image_size, **kwargs)
        self._runtime_metadata["resolution_variant"] = (
            f"{self.model_image_size} px instead of the native {_mvfa.NATIVE_IMAGE_SIZE}; "
            "position embeddings resized by the official create_model; map blur scaled with the size")


@register_adapter("iqeclip_518")
class IQECLIP518Adapter(_At518, IQECLIPAdapter):
    name = "iqeclip_518"


@register_adapter("iqeclip_fewshot_518")
class IQECLIPFewShot518Adapter(_At518, IQECLIPFewShotAdapter):
    name = "iqeclip_fewshot_518"

    # k_shot is spelled out: regime() reads the constructor's parameter names.
    def __init__(self, *, k_shot: int = _mvfa.K_SHOT, model_image_size: int = 518, **kwargs: object) -> None:
        super().__init__(k_shot=k_shot, model_image_size=model_image_size, **kwargs)
