"""IQE-CLIP (zero- and few-shot) and MadCLIP (few-shot), native 240 and 518.

The equivalence tests run each adapter and the official repository's own test
function on the same model and images, capture what the official code hands to its
AUROC, and require the same image scores and maps. They need the two checkouts and
the OpenAI ViT-L/14@336 weights:
  FPEVAL_IQECLIP_REPOSITORY, FPEVAL_MADCLIP_REPOSITORY, FPEVAL_CLIP_DOWNLOAD_ROOT
and are skipped without them.
"""

import csv
import json
import os
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from fpeval.adapters import _mvfa, base, create_adapter
from fpeval.adapters.base import register_adapter
from fpeval.adapters.iqeclip import SIGMA, accept_in_channel

from test_engine import SyntheticAdapter, _bidirectional_fixture, _evaluate_pair

NAMES = {"iqeclip": "zero_shot", "iqeclip_518": "zero_shot",
         "iqeclip_fewshot": "few_shot", "iqeclip_fewshot_518": "few_shot",
         "madclip_fewshot": "few_shot", "madclip_fewshot_518": "few_shot"}
CONFIGS = Path(__file__).resolve().parents[1] / "configs"


# ------------------------------------------------------------ registry, configs
def test_registered_with_the_right_regime():
    for name, regime in NAMES.items():
        assert name in base.adapter_names()
        assert base.regime(name) == regime, name


def test_example_configs():
    for name in NAMES:
        config = json.loads((CONFIGS / f"{name}.example.json").read_text())
        assert config["model"] == name
        assert config["gaussian_sigma"] == 0.0  # IQE-CLIP blurs inside; MadCLIP not at all
        for target, kwargs in config["model_kwargs_by_target"].items():
            assert kwargs["target_dataset"] == target
            assert kwargs["checkpoint_root"].startswith("/path/to/trained/")
            assert kwargs["checkpoint"] == "best"
            assert kwargs.get("k_shot") == (4 if NAMES[name] == "few_shot" else None)


def test_refuses_settings_without_weights():
    with pytest.raises(ValueError, match="k = 4 only"):
        create_adapter("iqeclip_fewshot", repository="-", target_dataset="mvtec", checkpoint_root="-", k_shot=2)
    with pytest.raises(ValueError, match="k = 4 only"):
        create_adapter("madclip_fewshot", repository="-", target_dataset="mvtec", checkpoint_root="-", k_shot=1)
    with pytest.raises(ValueError, match="mvtec' or 'visa"):
        create_adapter("iqeclip", repository="-", target_dataset="btad", checkpoint_root="-")
    with pytest.raises(ValueError, match="checkpoint must be"):
        create_adapter("iqeclip_518", repository="-", target_dataset="visa", checkpoint_root="-", checkpoint="x")


# ------------------------------------------------------------ min-max, shots
def test_min_max_is_fitted_on_the_clean_reference():
    clean = np.array([1.0, 3.0, 10.0, 30.0], dtype=np.float32)
    cats = ["a", "a", "b", "b"]
    attacked = np.array([5.0, 2.0, 20.0, 40.0], dtype=np.float32)
    per_cat = _mvfa.min_max(attacked, cats, clean, cats, per_category=True, eps=0.0)
    assert np.allclose(per_cat, [2.0, 0.5, 0.5, 1.5])  # outside [0, 1] when outside the clean range
    pooled = _mvfa.min_max(attacked, cats, clean, cats, per_category=False, eps=0.0)
    assert np.allclose(pooled, (attacked - 1.0) / 29.0)
    with_eps = _mvfa.min_max(clean, cats, clean, cats, per_category=True, eps=1e-4)
    assert np.allclose(with_eps, [0, 2 / (2 + 1e-4), 0, 20 / (20 + 1e-4)])
    # utils.normalize: a constant input gives zeros.
    assert not _mvfa.min_max(np.ones(2), ["a", "a"], np.ones(2), ["a", "a"], per_category=True, eps=0.0).any()
    with pytest.raises(ValueError, match="No clean reference"):
        _mvfa.min_max(attacked, ["c"] * 4, clean, cats, per_category=True, eps=0.0)


def test_iqeclip_prompts_land_on_the_model_device():
    """IQE-CLIP's _load_stages assigns (m.data = ...), so the cached CPU checkpoint must be
    moved to the model's device first, as test_*.py loads it there (map_location=device)."""
    from fpeval.adapters.iqeclip import IQECLIPAdapter

    def load_stages(model, params, exclude_key=None):  # IQE-CLIP utils._load_stages
        for n, m in model.named_parameters():
            if exclude_key and exclude_key in n:
                m.data = params[n].data

    clip = torch.nn.Module()
    clip.prompt = torch.nn.Parameter(torch.zeros(3, device="meta"))
    parts = {key: torch.nn.Linear(2, 2) for key in ("trainable_linearlayer", "New_Lan_Embed", "iqm", "query_linear")}
    model = SimpleNamespace(trainable_layer=parts["trainable_linearlayer"], New_Lan_Embed=parts["New_Lan_Embed"],
                            iqm=parts["iqm"], query_linear=parts["query_linear"], clip=clip,
                            query_tokens=torch.nn.Parameter(torch.zeros(4, device="meta")))
    state = {key: part.state_dict() for key, part in parts.items()}
    state.update(query_tokens=torch.ones(4), prompt=torch.ones(3))  # cached on the CPU
    adapter = IQECLIPAdapter.__new__(IQECLIPAdapter)
    adapter._model, adapter._load_stages, adapter._active = model, load_stages, None
    adapter._states = {"MVTec": state}
    adapter._activate("MVTec")
    assert clip.prompt.device.type == "meta"
    assert state["prompt"].device.type == "cpu"  # the cache itself stays on the CPU


def _shots(directory, k=4):
    directory.mkdir(parents=True, exist_ok=True)
    (directory / _mvfa.SHOTS_FILE).write_text(json.dumps({"k_shot": k, "seed": 42, "shots": {
        "mvtec": {"bottle": {"normal": ["bottle/train/good/000.png"], "abnormal": ["bottle/test/crack/003.png"]}},
        "visa": {}}}))


def test_held_out_shots(tmp_path):
    _shots(tmp_path)
    assert _mvfa.held_out_shots(tmp_path, "mvtec", 4) == ("bottle/test/crack/003.png",)
    assert _mvfa.held_out_shots(tmp_path, "visa", 4) == ()
    with pytest.raises(ValueError, match="4-shot"):
        _mvfa.held_out_shots(tmp_path, "mvtec", 2)
    with pytest.raises(FileNotFoundError):
        _mvfa.held_out_shots(tmp_path / "none", "mvtec", 4)


# ------------------------------------------------------------ engine: held-out shots
@register_adapter("test_excluding_adapter")
class ExcludingAdapter(SyntheticAdapter):
    name = "test_excluding_adapter"
    paths = ("bottle/test/crack/003.png",)

    def excluded_images(self):
        return self.paths


def _rows(path):
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def test_engine_drops_excluded_images_everywhere(tmp_path):
    mvtec = _bidirectional_fixture(tmp_path)
    output = _evaluate_pair(tmp_path, mvtec, "results", model="test_excluding_adapter")
    images = {row["protocol_id"] for row in _rows(output / "per_image.csv")}
    assert images and not any(item.endswith("crack/003") for item in images)
    for row in _rows(output / "summary.csv"):
        assert row["sample_count"] == "3"  # 2 normals + 1 of the 2 defects
    (v2,) = _rows(output / "summary_v2.csv")
    assert (v2["sample_count"], v2["defect_count"]) == ("3", "1")
    record = json.loads(next(output.glob("run_config*.json")).read_text())
    assert "test/bottle/crack/003" in json.dumps(record)
    # Without exclusion the same fixture scores all four.
    plain = _evaluate_pair(tmp_path, mvtec, "plain")
    assert {row["sample_count"] for row in _rows(plain / "summary.csv")} == {"4"}


def test_engine_refuses_an_unknown_excluded_image(tmp_path, monkeypatch):
    mvtec = _bidirectional_fixture(tmp_path)
    monkeypatch.setattr(ExcludingAdapter, "paths", ("bottle/test/crack/999.png",))
    with pytest.raises(ValueError, match="not found exactly once"):
        _evaluate_pair(tmp_path, mvtec, "results", model="test_excluding_adapter")


# ------------------------------------------------------------ official equivalence
IQE = os.environ.get("FPEVAL_IQECLIP_REPOSITORY")
MAD = os.environ.get("FPEVAL_MADCLIP_REPOSITORY")
WEIGHTS = os.environ.get("FPEVAL_CLIP_DOWNLOAD_ROOT")
needs_iqe = pytest.mark.skipif(not (IQE and WEIGHTS), reason="needs FPEVAL_IQECLIP_REPOSITORY and weights")
needs_mad = pytest.mark.skipif(not (MAD and WEIGHTS), reason="needs FPEVAL_MADCLIP_REPOSITORY and weights")
CLASS = "mvtec_bottle"


def _batch(size, n=4, seed=0):
    generator = torch.Generator().manual_seed(seed)
    images = torch.rand(n, 3, size, size, generator=generator)
    labels = torch.tensor([0, 0, 1, 1])
    masks = torch.zeros(n, 1, size, size)
    masks[2:, :, size // 4: size // 2, size // 4: size // 2] = 1.0
    return images, labels, masks


def _noise(parameters, seed):
    generator = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for parameter in parameters:
            parameter.add_(torch.randn(parameter.shape, generator=generator) * 0.05)


class _Capture:
    def __init__(self):
        self.calls = []

    def __call__(self, *args, **kwargs):
        self.calls.append([np.asarray(a.detach().cpu() if torch.is_tensor(a) else a) for a in args])
        return _Half(0.5)


class _Half(float):
    """IQE-CLIP calls .item() on the AUROC, MadCLIP rounds it."""

    def item(self):
        return float(self)


def _iqe_official(size, few):
    """The official model as test_*.py builds it, its trainable parts randomised and
    saved in train_*.py's format, and the test function of train_*.py."""
    module = "train_few" if few else "train_zero"
    clip_module, iqe_module, utils_module, script = _mvfa.import_repository(
        IQE, ("train_zero.py",), ("CLIP.clip", "CLIP.iqeclip", "utils", module))
    _mvfa.use_verified_backbone(clip_module, WEIGHTS)
    accept_in_channel(iqe_module)  # the published IQE_CLIP cannot be built without it
    configs = json.loads((Path(IQE) / "CLIP" / "model_configs" / "ViT-L-14-336.json").read_text())
    clip_model = clip_module.create_model(model_name="ViT-L-14-336", img_size=size, device="cpu",
                                          pretrained="openai", require_pretrained=True,
                                          deep_prompt_len=1, total_d_layer_len=11)
    clip_model.eval()
    model_optim = utils_module._freeze_stages(clip_model, "prompt")
    model = iqe_module.IQE_CLIP(clip_model, features_list=[6, 12, 18, 24], model_configs=configs,
                                prompt_len=2, iqm_config=str(Path(IQE) / "config" / "config_iqm.json"),
                                query_vison=True)
    trainable = (list(model.trainable_layer.parameters()) + list(model.New_Lan_Embed.parameters())
                 + list(model.iqm.parameters()) + [model.query_tokens]
                 + list(model.query_linear.parameters()) + list(model_optim.values()))
    _noise(trainable, seed=1)
    state = {"trainable_linearlayer": model.trainable_layer.state_dict(),
             "New_Lan_Embed": model.New_Lan_Embed.state_dict(), "iqm": model.iqm.state_dict(),
             "query_tokens": model.query_tokens, "query_linear": model.query_linear.state_dict()}
    state.update(model_optim)
    script.CLASS_INDEX[CLASS] = 1
    return model, state, script


def _official_iqe_outputs(model, script, size, images, labels, masks, monkeypatch):
    import torchmetrics

    capture = _Capture()
    monkeypatch.setattr(torchmetrics.functional, "auroc", capture)
    args = SimpleNamespace(use_global=True, img_size=size, obj=CLASS)
    logger = SimpleNamespace(info=lambda message: None)
    script.test(args, model, [(images, labels, masks)], [6, 12, 18, 24], logger)
    (scores, _), (maps, _) = capture.calls
    return scores, maps


@needs_iqe
@pytest.mark.parametrize("few", [False, True], ids=["zero", "few"])
@pytest.mark.parametrize("size", [240, 518])
def test_iqeclip_matches_the_official_test(tmp_path, monkeypatch, few, size):
    images, labels, masks = _batch(size)
    model, state, script = _iqe_official(size, few)
    root = tmp_path / "trained"
    if few:
        _shots(root / "few")
        torch.save(state, root / "few" / f"{CLASS}_4.pth")
    else:
        (root / "zero").mkdir(parents=True)
        torch.save(state, root / "zero" / "MVTec.pth")
    expected_scores, expected_maps = _official_iqe_outputs(model, script, size, images, labels, masks, monkeypatch)

    name = ("iqeclip_fewshot" if few else "iqeclip") + ("_518" if size == 518 else "")
    adapter = create_adapter(name, repository=IQE, target_dataset="mvtec", checkpoint_root=str(root),
                             download_root=WEIGHTS, device="cpu")
    assert adapter.model_image_size == size
    assert adapter.sigma == pytest.approx(SIGMA * size / 240)
    adapter.sigma = SIGMA  # the official code blurs with sigma 8 at any --img_size
    categories = ["bottle"] * len(images)
    scores, maps = adapter.predict(images, categories)
    maps = adapter.postprocess_anomaly_maps(maps, categories)
    scores = adapter.postprocess_image_scores(scores, None, None, categories, maps=maps)
    assert maps.shape == (4, size, size)
    np.testing.assert_allclose(scores, expected_scores, rtol=1e-4, atol=1e-4)  # CPU thread order: ~1e-5 noise
    np.testing.assert_allclose(maps, expected_maps, rtol=1e-4, atol=1e-4)  # CPU thread order: ~1e-5 noise
    # Loaded weights equal the checkpoint.
    for key in ("trainable_linearlayer", "iqm"):
        module = adapter._model.trainable_layer if key == "trainable_linearlayer" else adapter._model.iqm
        for name_, tensor in state[key].items():
            assert torch.equal(module.state_dict()[name_].cpu(), tensor.cpu()), name_
    if few:
        assert adapter.excluded_images() == ("bottle/test/crack/003.png",)
    adapter.close()


@needs_mad
@pytest.mark.parametrize("size", [240, 518])
def test_madclip_matches_the_official_test(tmp_path, monkeypatch, size):
    monkeypatch.setitem(sys.modules, "wandb", types.ModuleType("wandb"))
    clip_module, adapter_module, prompt_module, loss_module, script = _mvfa.import_repository(
        MAD, ("train.py",), ("CLIP.clip", "CLIP.adapter_shared", "Prompt.promptChooser", "loss", "train"))
    _mvfa.use_verified_backbone(clip_module, WEIGHTS)
    args = SimpleNamespace(img_size=size, features_list=[6, 12, 18, 24], visionA="MFCFC",
                           contrast_mood="yes", text_mood="learnable_all", loss_type="sigmoid",
                           dec_type="mean", learning_rate=0.001, obj=CLASS)
    monkeypatch.setitem(prompt_module.REAL_NAME, CLASS, "bottle")
    monkeypatch.setitem(script.CLASS_INDEX, CLASS, 1)
    clip_model = clip_module.create_model(model_name="ViT-L-14-336", img_size=size, device="cpu",
                                          pretrained="openai", require_pretrained=True)
    clip_model.eval()
    model = adapter_module.CLIP_Inplanted(args, clip_model=clip_model)
    model.eval()
    loss_det = loss_module.Loss_detection(args=args, device="cpu", loss_type="sigmoid", dec_type="mean", lr=0.001)
    chooser = prompt_module.PromptChooser(clip_model, args, "cpu")
    _noise(list(model.normal_det_adapters.parameters()) + list(model.abnormal_det_adapters.parameters())
           + list(chooser.prompt_maker_normal.parameters()) + list(chooser.prompt_maker_abnormal.parameters()), 2)
    state = chooser.save_prompt({"normal_det_adapters": model.normal_det_adapters.state_dict(),
                                 "abnormal_det_adapters": model.abnormal_det_adapters.state_dict()})
    root = tmp_path / "madclip"
    _shots(root)
    torch.save(state, root / f"{CLASS}.pth")

    images, labels, masks = _batch(size)
    capture = _Capture()
    monkeypatch.setattr(script, "roc_auc_score", capture)
    script.test(SimpleNamespace(obj=CLASS), model, [(images, labels, masks)], chooser, loss_det)
    (_, expected_pixels), (_, expected_scores) = capture.calls

    name = "madclip_fewshot" + ("_518" if size == 518 else "")
    adapter = create_adapter(name, repository=MAD, target_dataset="mvtec", checkpoint_root=str(root),
                             download_root=WEIGHTS, device="cpu")
    categories = ["bottle"] * len(images)
    scores, maps = adapter.predict(images, categories)
    maps = adapter.postprocess_anomaly_maps(maps, categories)
    scores = adapter.postprocess_image_scores(scores, None, None, categories, maps=maps)
    assert maps.shape == (4, size, size)
    np.testing.assert_allclose(maps.reshape(-1), expected_pixels, rtol=1e-4, atol=1e-4)  # CPU thread order: ~1e-5 noise
    np.testing.assert_allclose(scores, expected_scores, rtol=1e-4, atol=1e-4)  # CPU thread order: ~1e-5 noise
    assert adapter.excluded_images() == ("bottle/test/crack/003.png",)
    adapter.close()
