"""A cohort normalization is fitted once, on the images the thresholds are calibrated on.

Adapters whose official test code min/max-normalizes over the test set (AA-CLIP,
MoECLIP, APRIL-GAN, Bayes-PFL, DictAS, VCP-CLIP, ReMP-AD, IQE-CLIP, MadCLIP) are
normalized against the clean predictions of the calibration images, both when the
thresholds are fitted and in every condition, so each threshold is applied on the
scale it was fitted in - also to the attack-train cohort.
"""

import csv
import hashlib
import json

import numpy as np
from PIL import Image
import torch

from fpeval.adapters.base import ModelAdapter, register_adapter

from test_attack_train_partition import MANIFEST, PROTOCOL, _row, _run, _write

# Held-out images 60/120/140/200 (two normals, two defects); the fitted ones reach
# further (0 and 255), so the two cohorts have different min/max.
EVALUATION = {"good/000": 60, "good/001": 120, "crack/002": 140, "crack/003": 200}
TRAIN = {"good/004": 0, "crack/005": 255}


@register_adapter("minmax_probe")
class MinMaxProbe(ModelAdapter):
    """Score = image mean, min/max-normalized per category against a reference."""

    name = "minmax_probe"

    def __init__(self, **kwargs):
        pass

    def predict(self, images, categories):
        return images.mean(dim=(1, 2, 3)).numpy(), images.mean(dim=1).numpy()

    def postprocess_image_scores(self, scores, map_mins, map_maxs, categories, *, maps=None):
        return self._scale(scores, scores)

    def postprocess_image_scores_with_reference(self, scores, map_mins, map_maxs, categories, *,
                                                reference_scores, reference_map_mins,
                                                reference_map_maxs, reference_categories,
                                                maps=None, reference_maps=None):
        return self._scale(scores, reference_scores)

    @staticmethod
    def _scale(values, reference):
        low, high = float(np.min(reference)), float(np.max(reference))
        return (np.asarray(values, dtype=np.float32) - low) / (high - low)

    def close(self):
        pass


def _build(root):
    mvtec = root / "mvtec"
    for name, value in {**EVALUATION, **TRAIN}.items():
        path = mvtec / "bottle" / "test" / f"{name}.png"
        path.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(np.full((8, 8, 3), value, dtype=np.uint8)).save(path)
        if name.startswith("crack"):
            mask = mvtec / "bottle" / "ground_truth" / f"{name}_mask.png"
            mask.parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(np.full((8, 8), 255, dtype=np.uint8)).save(mask)
    bundle = root / "attacks" / "setups" / "frozen_prompt" / "ep100_eps2" / "canonical_clip_per_dataset"
    perturbation = bundle / "perturbations" / "normal.pt"
    perturbation.parent.mkdir(parents=True)
    torch.save({"delta": torch.full((3, 8, 8), 0.1)}, perturbation)
    label = lambda name: int(name.startswith("crack"))
    _write(bundle / "evaluation_test_indices.csv", PROTOCOL,
           [_row(name, label(name), "evaluation") for name in EVALUATION])
    _write(bundle / "attack_train_indices.csv", PROTOCOL,
           [_row(name, label(name), "attack_train") for name in TRAIN])
    _write(bundle / "attack_manifest.csv", MANIFEST,
           [{"scope": "per_dataset", "source_dataset": "mvtec", "target_dataset": "mvtec",
             "direction": "normal_to_abnormal", "source_label": 0, "target_label": 1,
             "loss_mode": "global", "evaluation_attacked_image_count": 2,
             "perturbation_file": "perturbations/normal.pt",
             "artifact_sha256": hashlib.sha256(perturbation.read_bytes()).hexdigest(),
             "image_size": 8, "epsilon": 0.2}])
    return mvtec


def _images(output):
    with (output / "per_image.csv").open(newline="") as handle:
        rows = [row for row in csv.DictReader(handle) if row["pixel_threshold_mode"] == "fixed_0_5"]
    return {(row["partition"], row["protocol_id"].split("/", 2)[2]): row for row in rows}


def test_thresholds_and_every_cohort_share_one_normalization(tmp_path):
    mvtec = _build(tmp_path)
    output, _ = _run(tmp_path, mvtec, model="minmax_probe", scopes=("per_dataset",),
                     evaluate_attack_train=True)
    images = _images(output)
    threshold = json.loads((output / "thresholds.json").read_text())["targets"]["mvtec"]["bottle"]
    # Normalized against the held-out clean images (min 60, max 200) everywhere.
    scale = lambda value: (value / 255 - 60 / 255) / (200 / 255 - 60 / 255)
    for name, value in EVALUATION.items():
        assert float(images[("evaluation", name)]["clean_score"]) == pytest_approx(scale(value))
    for name, value in TRAIN.items():
        assert float(images[("attack_train", name)]["clean_score"]) == pytest_approx(scale(value))
    # The threshold is one of the held-out clean scores on that same scale, and it
    # reproduces the calibrated F1 on them.
    held_out = [float(images[("evaluation", name)]["clean_score"]) for name in EVALUATION]
    assert any(abs(threshold["image_f1"] - score) < 1e-6 for score in held_out)
    labels = np.array([int(name.startswith("crack")) for name in EVALUATION])
    predictions = (np.array(held_out) >= threshold["image_f1"]).astype(int)
    tp, fp = int((predictions & labels).sum()), int((predictions & (1 - labels)).sum())
    fn = int(((1 - predictions) & labels).sum())
    assert 100 * 2 * tp / (2 * tp + fp + fn) == pytest_approx(threshold["image_f1_max"])


def pytest_approx(value):
    import pytest

    return pytest.approx(value, abs=1e-5)


def test_an_adapter_without_normalization_is_unchanged(tmp_path):
    """The identity normalization gives the same rows as before: no reference is applied."""
    mvtec = _build(tmp_path)
    output, rows = _run(tmp_path, mvtec, model="train_partition_probe", scopes=("per_dataset",),
                        evaluate_attack_train=True)
    images = _images(output)
    for name, value in {**EVALUATION, **TRAIN}.items():
        partition = "attack_train" if name in TRAIN else "evaluation"
        assert float(images[(partition, name)]["clean_score"]) == pytest_approx(value / 255)
