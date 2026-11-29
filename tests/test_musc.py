"""MuSc: the adapter must reproduce the official per-category pipeline.

The checks against the official code need a checkout of xrli-U/MuSc:
    FPEVAL_MUSC_REPOSITORY=/path/to/MuSc pytest tests/test_musc.py
They use the official LNAMD, MSM and RsCIN modules with a small stand-in for
CLIP, so they run on the CPU without downloading the backbone.
"""

import inspect
import json
import math
import os
from pathlib import Path
import re

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from fpeval.adapters import adapter_names, base, regime
from fpeval.adapters import musc


# ------------------------------------------------------------ no repository needed
def test_registered_as_a_zero_shot_transductive_model():
    assert "musc" in adapter_names()
    assert regime("musc") == "zero_shot"
    assert base._ADAPTERS["musc"].transductive is True


def test_example_config_uses_the_official_settings():
    config = json.loads(Path("configs/musc.example.json").read_text(encoding="utf-8"))
    assert config["model"] == "musc"
    assert config["image_size"] == 518
    # musc.py upsamples the maps and applies no gaussian filter.
    assert config["gaussian_sigma"] == 0.0
    for target in ("mvtec", "visa"):
        assert config["model_kwargs_by_target"][target]["target_dataset"] == target


def test_rejects_settings_it_cannot_reproduce():
    with pytest.raises(ValueError, match="518"):
        musc.MuScAdapter(repository="x", target_dataset="mvtec", image_size=336)
    with pytest.raises(ValueError, match="mvtec"):
        musc.MuScAdapter(repository="x", target_dataset="btad")


def test_reports_an_incomplete_repository(tmp_path):
    with pytest.raises(FileNotFoundError, match="MuSc"):
        musc.MuScAdapter(repository=str(tmp_path), target_dataset="mvtec", device="cpu")


# ------------------------------------------------------------ official repository
def _official_root() -> Path:
    repository = os.environ.get("FPEVAL_MUSC_REPOSITORY")
    if not repository:
        pytest.skip("set FPEVAL_MUSC_REPOSITORY to check against the official repo")
    return Path(repository)


def _defaults():
    parameters = inspect.signature(musc.MuScAdapter.__init__).parameters
    return {name: parameter.default for name, parameter in parameters.items()}


def test_defaults_are_the_official_ones():
    root = _official_root()
    defaults = _defaults()
    script = (root / "scripts" / "musc.sh").read_text(encoding="utf-8")
    # The first two commands of musc.sh are the paper's MVTec AD and VisA runs.
    for dataset in ("mvtec_ad", "visa"):
        command = re.search(rf"--dataset_name {dataset}.*?--save_excel", script, re.S).group(0)
        assert f"--backbone_name {defaults['backbone']}" in command
        assert f"--pretrained {defaults['pretrained']}" in command
        assert "--feature_layers " + " ".join(map(str, defaults["feature_layers"])) in command
        assert f"--img_resize {defaults['image_size']}" in command
        assert "--r_list " + " ".join(map(str, defaults["r_list"])) in command
        assert f"--batch_size {defaults['batch_size']}" in command
        assert "--divide_num 1" in command
    source = (root / "models" / "musc.py").read_text(encoding="utf-8")
    assert "self.features_list = [l+1 for l in cfg['models']['feature_layers']]" in source
    assert "MSM(Z=Z, device=self.device, topmin_min=0, topmin_max=0.3)" in source
    assert "size=self.image_size, mode='bilinear', align_corners=True" in source
    assert re.search(
        r"if self\.dataset == 'visa':\s*k_score = \[1, 8, 9\]\s*"
        r"elif self\.dataset == 'mvtec_ad':\s*k_score = \[1, 2, 3\]", source
    )
    assert musc.RSCIN_K == {"mvtec": [1, 2, 3], "visa": [1, 8, 9]}
    constants = (root / "models" / "backbone" / "open_clip" / "constants.py").read_text(encoding="utf-8")
    mean = re.search(r"OPENAI_DATASET_MEAN = \(([^)]*)\)", constants).group(1)
    std = re.search(r"OPENAI_DATASET_STD = \(([^)]*)\)", constants).group(1)
    assert tuple(float(v) for v in mean.split(",")) == musc.CLIP_MEAN
    assert tuple(float(v) for v in std.split(",")) == musc.CLIP_STD


class _FakeCLIP(torch.nn.Module):
    """Deterministic stand-in for ViT-L/14-336 at 518: a 37x37 patch grid."""

    def __init__(self, layers, width=12):
        super().__init__()
        generator = torch.Generator().manual_seed(0)
        self.patch = torch.randn(len(layers), 3 * 14 * 14, width, generator=generator)
        self.layers = list(layers)

    def encode_image(self, image, out_layers):
        assert list(out_layers) == self.layers
        patches = F.unfold(image, kernel_size=14, stride=14).transpose(1, 2)  # B, 1369, 588
        tokens = []
        for index in range(len(out_layers)):
            body = torch.tanh(patches @ self.patch[index])
            tokens.append(torch.cat([body.mean(1, keepdim=True), body], dim=1))  # B, 1370, W
        # A class token that differs from image to image, so RsCIN's
        # neighbour ranking has no near-ties.
        pooled = F.adaptive_avg_pool2d(image, 4).flatten(1)
        pooled = pooled - pooled.mean(1, keepdim=True)
        return pooled, tokens


def _adapter(monkeypatch, root, target="mvtec"):
    lnamd = musc._load_file(root / "models" / "modules" / "_LNAMD.py", "musc_lnamd")
    msm = musc._load_file(root / "models" / "modules" / "_MSM.py", "musc_msm")
    rscin = musc._load_file(root / "models" / "modules" / "_RsCIN.py", "musc_rscin")
    created = {}

    class FakeOpenCLIP:
        @staticmethod
        def create_model_and_transforms(name, size, pretrained=None):
            created.update(name=name, size=size, pretrained=pretrained)
            return _FakeCLIP([6, 12, 18, 24]), None, None

    monkeypatch.setattr(musc, "_import_official_repository",
                        lambda repository: (FakeOpenCLIP, lnamd, msm, rscin))
    adapter = musc.MuScAdapter(repository=str(root), target_dataset=target, device="cpu")
    assert created == {"name": "ViT-L-14-336", "size": 518, "pretrained": "openai"}
    return adapter, (lnamd, msm, rscin)


DEFECTS = 3  # the last three images of a set


def _images(count, seed=1):
    """Normal images with a tint of their own; the last three carry one defect
    each, at its own place and colour (MuSc cannot find a defect that many
    images share, since those images then vouch for each other)."""
    generator = torch.Generator().manual_seed(seed)
    images = []
    for _ in range(count):
        tint = torch.rand(3, 1, 1, generator=generator) * 0.02 + 0.45
        images.append((tint + torch.rand(3, 518, 518, generator=generator) * 0.1).clamp(0, 1))
    for number, image in enumerate(images[-DEFECTS:]):
        top, left = 60 + 140 * number, 300 - 120 * number
        image[:, top:top + 56, left:left + 56] = torch.tensor([1.0, 0.0, 1.0 - 0.5 * number]).view(3, 1, 1)
    return images


def _official(model, modules, images, k_score):
    """models/musc.py make_category_data, lines 150-248, with the dataloader
    replaced by the same normalised tensors and batch size 4."""
    LNAMD, MSM, RsCIN = modules[0].LNAMD, modules[1].MSM, modules[2].RsCIN
    device = torch.device("cpu")
    features_list = [l + 1 for l in [5, 11, 17, 23]]
    r_list, image_size = [1, 3, 5], 518
    mean = torch.tensor(musc.CLIP_MEAN).view(1, 3, 1, 1)
    std = torch.tensor(musc.CLIP_STD).view(1, 3, 1, 1)
    class_tokens, patch_tokens_list = [], []
    for start in range(0, len(images), 4):
        input_image = (torch.stack(images[start:start + 4]) - mean) / std
        with torch.no_grad():
            image_features, patch_tokens = model.encode_image(input_image, features_list)
            image_features /= image_features.norm(dim=-1, keepdim=True)
            patch_tokens = [patch_tokens[l].cpu() for l in range(len(features_list))]
        image_features = [image_features[bi].squeeze().cpu().numpy() for bi in range(image_features.shape[0])]
        class_tokens.extend(image_features)
        patch_tokens_list.append(patch_tokens)
    feature_dim = patch_tokens_list[0][0].shape[-1]
    anomaly_maps_r = torch.tensor([]).double()
    for r in r_list:
        LNAMD_r = LNAMD(device=device, r=r, feature_dim=feature_dim, feature_layer=features_list)
        Z_layers = {}
        for im in range(len(patch_tokens_list)):
            patch_tokens = [p.to(device) for p in patch_tokens_list[im]]
            with torch.no_grad():
                features = LNAMD_r._embed(patch_tokens)
                features /= features.norm(dim=-1, keepdim=True)
                for l in range(len(features_list)):
                    Z_layers.setdefault(str(l), []).append(features[:, :, l, :])
        anomaly_maps_l = torch.tensor([]).double()
        for l in Z_layers.keys():
            Z = torch.cat(Z_layers[l], dim=0).to(device)
            anomaly_maps_msm = MSM(Z=Z, device=device, topmin_min=0, topmin_max=0.3)
            anomaly_maps_l = torch.cat((anomaly_maps_l, anomaly_maps_msm.unsqueeze(0).cpu()), dim=0)
        anomaly_maps_l = torch.mean(anomaly_maps_l, 0)
        anomaly_maps_r = torch.cat((anomaly_maps_r, anomaly_maps_l.unsqueeze(0)), dim=0)
    anomaly_maps_iter = torch.mean(anomaly_maps_r, 0)
    B, L = anomaly_maps_iter.shape
    H = int(np.sqrt(L))
    anomaly_maps = F.interpolate(anomaly_maps_iter.view(B, 1, H, H), size=image_size,
                                 mode="bilinear", align_corners=True).cpu().numpy()
    ac_score = np.array(anomaly_maps).reshape(B, -1).max(-1)
    scores_cls = RsCIN(ac_score, class_tokens, k_list=k_score)
    return np.array(scores_cls), anomaly_maps[:, 0]


@pytest.mark.parametrize("target, k_score", [("mvtec", [1, 2, 3]), ("visa", [1, 8, 9])])
def test_one_category_matches_the_official_pipeline(monkeypatch, target, k_score):
    root = _official_root()
    adapter, modules = _adapter(monkeypatch, root, target)
    images = _images(10)
    scores, maps = adapter.predict_set(images, ["bottle"] * len(images))
    expected_scores, expected_maps = _official(adapter._model, modules, images, k_score)
    assert maps.shape == (10, 518, 518) and maps.dtype == np.float32
    np.testing.assert_allclose(scores, expected_scores, rtol=1e-6, atol=1e-7)
    np.testing.assert_allclose(maps, expected_maps.astype(np.float32), rtol=1e-6, atol=1e-7)
    # Mutual scoring finds each defect: its map peak is above every normal
    # image's. (RsCIN then smooths the scores over class-token neighbours.)
    peaks = maps.reshape(10, -1).max(-1)
    assert peaks[-DEFECTS:].min() > peaks[:-DEFECTS].max()


def test_categories_are_scored_as_separate_sets(monkeypatch):
    root = _official_root()
    adapter, modules = _adapter(monkeypatch, root)
    first, second = _images(10, seed=1), _images(10, seed=2)
    # Interleaved, as a cohort may list them.
    images = [image for pair in zip(first, second) for image in pair]
    categories = ["bottle", "cable"] * 10
    scores, maps = adapter.predict_set(images, categories)
    for offset, own in ((0, first), (1, second)):
        alone_scores, alone_maps = _official(adapter._model, modules, own, [1, 2, 3])
        np.testing.assert_allclose(scores[offset::2], alone_scores, rtol=1e-6, atol=1e-7)
        np.testing.assert_allclose(maps[offset::2], alone_maps.astype(np.float32), rtol=1e-6, atol=1e-7)


def test_image_order_does_not_change_the_result(monkeypatch):
    # MuSc scores each image against all the others, so the cohort's order
    # (ours differs from the official sorted file order) must not matter.
    root = _official_root()
    adapter, _ = _adapter(monkeypatch, root)
    images = _images(10)
    order = [7, 2, 9, 0, 5, 3, 8, 1, 6, 4]
    scores, maps = adapter.predict_set(images, ["bottle"] * 10)
    shuffled_scores, shuffled_maps = adapter.predict_set([images[i] for i in order], ["bottle"] * 10)
    np.testing.assert_allclose(shuffled_scores, scores[order], rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(shuffled_maps, maps[order], rtol=1e-5, atol=1e-6)
