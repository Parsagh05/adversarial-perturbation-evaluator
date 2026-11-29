"""End-to-end manifest-driven evaluation engine."""

from __future__ import annotations

from dataclasses import asdict, replace
import csv
import gc
import json
import math
import os
import tempfile
import uuid
from pathlib import Path, PurePosixPath
from collections import defaultdict
from collections.abc import Iterable, Sequence
from typing import Any

import shutil

import numpy as np
from scipy.ndimage import gaussian_filter
import torch
import torch.nn.functional as F
from tqdm.auto import tqdm

from .adapters import create_adapter, regime
from .archive import archive_directory
from .attacks import Attack, discover_attacks, materialize_input
from .config import EvaluationConfig
from .data import Sample, discover_dataset, load_image, load_mask, sample_index
from .metrics import (
    classification,
    optimal_f1,
    performance,
    pixel_performance,
    targeted_images,
    targeted_pixels,
    topk_region,
)
from .provenance import (
    RunRecord,
    attacks as provenance_attacks,
    cohort as provenance_cohort,
    write_json,
)
from .qualitative import export_samples
from .structured import (
    compact_sample_condition_id,
    model_sibling_root,
    separated_root,
    slice_root,
    write_separated_numerical,
    write_separated_v2,
)


Prediction = tuple[float, np.ndarray]

# Folder the current target's maps are spilled to under maps_on_disk; None
# keeps them in memory. Set and cleared by _run_conditions per target.
_MAP_DIR: Path | None = None


def _spill_maps(maps: np.ndarray | Sequence[np.ndarray]) -> list[np.ndarray]:
    """Rows of ``maps`` backed by a file in _MAP_DIR instead of memory.

    The values are written and read back as float32 unchanged. On POSIX the
    file is unlinked at once, so its disk space is freed as soon as the last
    row referencing it is dropped; elsewhere it waits for the target's folder
    to be removed.
    """
    if _MAP_DIR is None or len(maps) == 0:
        return list(maps)
    first = np.asarray(maps[0])
    if any(np.shape(item) != first.shape for item in maps):
        return list(maps)
    path = _MAP_DIR / f"{uuid.uuid4().hex}.npy"
    stored = np.lib.format.open_memmap(
        path, mode="w+", dtype=np.float32, shape=(len(maps), *first.shape)
    )
    for index, item in enumerate(maps):
        stored[index] = item
    stored.flush()
    del stored
    view = np.load(path, mmap_mode="r")
    try:
        os.remove(path)
    except OSError:
        pass
    return list(view)


def _spill_predictions(predictions: dict[str, Prediction]) -> dict[str, Prediction]:
    if _MAP_DIR is None:
        return predictions
    ids = list(predictions)
    maps = _spill_maps([predictions[sample_id][1] for sample_id in ids])
    return {
        sample_id: (predictions[sample_id][0], anomaly_map)
        for sample_id, anomaly_map in zip(ids, maps)
    }


def _chunks(items: Sequence[Any], size: int) -> Iterable[Sequence[Any]]:
    for start in range(0, len(items), size):
        yield items[start : start + size]


def _predict_clean(adapter: Any, samples: list[Sample], config: EvaluationConfig) -> dict[str, Prediction]:
    predictions: dict[str, Prediction] = {}
    for batch in tqdm(list(_chunks(samples, config.batch_size)), desc="clean inference", leave=False):
        images = torch.stack([load_image(sample, config.image_size) for sample in batch])
        scores, maps = adapter.predict(images, [sample.category for sample in batch])
        if scores.shape != (len(batch),) or len(maps) != len(batch):
            raise ValueError("Adapter returned an invalid batch shape")
        for sample, score, anomaly_map in zip(batch, scores, maps):
            array = np.asarray(anomaly_map, dtype=np.float32)
            if array.ndim != 2 or not np.isfinite(array).all() or not np.isfinite(score):
                raise ValueError("Adapter predictions must be finite [B] and [B,H,W]")
            predictions[sample.protocol_id] = (float(score), array)
    return _spill_predictions(predictions)


def _predict_attacked(
    adapter: Any,
    samples: list[Sample],
    delta: torch.Tensor,
    delta_index: dict[str, int],
    config: EvaluationConfig,
) -> tuple[dict[str, Prediction], dict[str, float]]:
    predictions: dict[str, Prediction] = {}
    distances: dict[str, float] = {}
    for batch in tqdm(list(_chunks(samples, config.batch_size)), desc="adversarial inference", leave=False):
        clean = torch.stack([load_image(sample, config.image_size) for sample in batch])
        perturbations = torch.stack([delta[delta_index[sample.protocol_id]] for sample in batch])
        adversarial = (clean + perturbations).clamp(0, 1)
        linf = (adversarial - clean).abs().flatten(1).amax(dim=1).numpy()
        scores, maps = adapter.predict(adversarial, [sample.category for sample in batch])
        for sample, score, anomaly_map, distance in zip(batch, scores, maps, linf):
            array = np.asarray(anomaly_map, dtype=np.float32)
            if array.ndim != 2 or not np.isfinite(array).all() or not np.isfinite(score):
                raise ValueError("Adapter predictions must be finite [B] and [B,H,W]")
            predictions[sample.protocol_id] = (float(score), array)
            distances[sample.protocol_id] = float(distance)
    return _spill_predictions(predictions), distances


class _CohortImages:
    """A cohort's images, loaded on access, with any perturbations applied."""

    def __init__(
        self, samples: list[Sample], image_size: int,
        perturbations: dict[str, torch.Tensor] | None = None,
    ) -> None:
        self._samples = samples
        self._image_size = image_size
        self._perturbations = perturbations or {}
        self.linf: dict[str, float] = {}

    def __len__(self) -> int:
        return len(self._samples)

    def __getitem__(self, index: int) -> torch.Tensor:
        sample = self._samples[index]
        clean = load_image(sample, self._image_size)
        delta = self._perturbations.get(sample.protocol_id)
        if delta is None:
            return clean
        adversarial = (clean + delta).clamp(0, 1)
        self.linf[sample.protocol_id] = float((adversarial - clean).abs().max())
        return adversarial


def _predict_set(
    adapter: Any,
    samples: list[Sample],
    config: EvaluationConfig,
    perturbations: dict[str, torch.Tensor] | None = None,
) -> tuple[dict[str, Prediction], dict[str, float]]:
    """Score a cohort as one set, the perturbed images in place of their originals.

    A transductive model's output for every image depends on the rest of the
    set, so an attack reaches the unattacked images too and the whole cohort
    is scored again rather than only the attacked part.
    """
    images = _CohortImages(samples, config.image_size, perturbations)
    scores, maps = adapter.predict_set(images, [sample.category for sample in samples])
    if np.shape(scores) != (len(samples),) or len(maps) != len(samples):
        raise ValueError("Adapter returned an invalid set shape")
    predictions: dict[str, Prediction] = {}
    for sample, score, anomaly_map in zip(samples, scores, maps):
        array = np.asarray(anomaly_map, dtype=np.float32)
        if array.ndim != 2 or not np.isfinite(array).all() or not np.isfinite(score):
            raise ValueError("Adapter predictions must be finite [B] and [B,H,W]")
        predictions[sample.protocol_id] = (float(score), array)
    return _spill_predictions(predictions), {sample.protocol_id: images.linf.get(sample.protocol_id, 0.0) for sample in samples}


def _perturbations(attack: Attack, config: EvaluationConfig) -> dict[str, torch.Tensor]:
    """Each attacked image of a condition mapped to the delta it receives."""
    delta, delta_index = attack.load(verify_checksum=config.verify_checksums)
    return {sample_id: delta[delta_index[sample_id]] for sample_id in attack.attacked_ids}


def _resize_maps(maps: Sequence[np.ndarray], size: int, sigma: float) -> np.ndarray:
    tensor = torch.from_numpy(np.stack(maps).astype(np.float32))[:, None]
    output = F.interpolate(tensor, size=(size, size), mode="bilinear", align_corners=False)[:, 0].numpy()
    if sigma > 0:
        output = np.stack([gaussian_filter(item, sigma=sigma) for item in output])
    return output.astype(np.float32)


def _postprocess_predictions(
    adapter: Any,
    samples: list[Sample],
    predictions: dict[str, Prediction],
    *,
    reference_samples: list[Sample] | None = None,
    reference_predictions: dict[str, Prediction] | None = None,
) -> dict[str, Prediction]:
    """Run optional model-specific cohort normalization and score aggregation."""

    raw_maps = np.stack([predictions[sample.protocol_id][1] for sample in samples])
    categories = [sample.category for sample in samples]
    if reference_samples is None or reference_predictions is None:
        processed_maps = adapter.postprocess_anomaly_maps(raw_maps, categories)
    else:
        reference_raw_maps = np.stack(
            [reference_predictions[sample.protocol_id][1] for sample in reference_samples]
        )
        processed_maps = adapter.postprocess_anomaly_maps_with_reference(
            raw_maps,
            categories,
            reference_maps=reference_raw_maps,
            reference_categories=[sample.category for sample in reference_samples],
        )
    processed_maps = np.asarray(processed_maps, dtype=np.float32)
    if processed_maps.shape != raw_maps.shape or not np.isfinite(processed_maps).all():
        raise ValueError("Adapter map postprocessing must preserve shape and finite values")
    scores = np.asarray(
        [predictions[sample.protocol_id][0] for sample in samples], dtype=np.float32
    )
    maps = list(processed_maps)
    map_mins = np.asarray([item.min() for item in maps], dtype=np.float32)
    map_maxs = np.asarray([item.max() for item in maps], dtype=np.float32)
    if reference_samples is None or reference_predictions is None:
        processed = adapter.postprocess_image_scores(
            scores, map_mins, map_maxs, categories, maps=processed_maps
        )
    else:
        reference_scores = np.asarray(
            [reference_predictions[sample.protocol_id][0] for sample in reference_samples],
            dtype=np.float32,
        )
        reference_maps = adapter.postprocess_anomaly_maps(
            np.stack(
                [
                    reference_predictions[sample.protocol_id][1]
                    for sample in reference_samples
                ]
            ),
            [sample.category for sample in reference_samples],
        )
        processed = adapter.postprocess_image_scores_with_reference(
            scores,
            map_mins,
            map_maxs,
            categories,
            reference_scores=reference_scores,
            reference_map_mins=np.asarray(
                [item.min() for item in reference_maps], dtype=np.float32
            ),
            reference_map_maxs=np.asarray(
                [item.max() for item in reference_maps], dtype=np.float32
            ),
            reference_categories=[sample.category for sample in reference_samples],
            maps=processed_maps,
            reference_maps=reference_maps,
        )
    processed = np.asarray(processed, dtype=np.float32)
    if processed.shape != (len(samples),) or not np.isfinite(processed).all():
        raise ValueError("Adapter score postprocessing must return one finite score per sample")
    return {
        sample.protocol_id: (float(score), anomaly_map)
        for sample, score, anomaly_map in zip(samples, processed, _spill_maps(processed_maps))
    }


def _fixed_region(record: dict[str, Any], size: int) -> np.ndarray:
    mode = str(record.get("normal_local_target") or "fixed_region")
    if mode == "full_image":
        return np.ones((size, size), dtype=bool)
    if mode != "fixed_region":
        raise ValueError(f"Unknown normal_local_target: {mode}")
    fraction = float(record.get("normal_target_region_fraction") or 0.25)
    center_x = float(record.get("normal_target_center_x") or 0.5)
    center_y = float(record.get("normal_target_center_y") or 0.5)
    if not 0 < fraction <= 1 or not 0 <= center_x <= 1 or not 0 <= center_y <= 1:
        raise ValueError("Invalid fixed target-region metadata")
    height = max(1, round(size * fraction))
    width = max(1, round(size * fraction))
    row = round(center_y * (size - 1))
    column = round(center_x * (size - 1))
    top = min(max(row - height // 2, 0), size - height)
    left = min(max(column - width // 2, 0), size - width)
    result = np.zeros((size, size), dtype=bool)
    result[top : top + height, left : left + width] = True
    return result


def _json_value(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, tuple):
        return list(value)
    if isinstance(value, float) and not math.isfinite(value):
        return None
    raise TypeError(type(value).__name__)


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        raise ValueError(f"Refusing to write an empty CSV: {path}")
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def _condition_fields(attack: Attack) -> dict[str, Any]:
    names = (
        "prompt_mode", "setup_id", "source_dataset", "target_dataset", "scope",
        "category", "direction", "source_label", "target_label", "loss_formulation",
        # How the generator filed this bundle: everything shaping the attack
        # except the budget, and the one budget this scope spends. They are the
        # directory levels, carried as columns so a row names its own place.
        "settings", "scope_budget",
        "loss_mode", "epsilon", "image_size",
        # The generator budgets each scope in epochs and derives the step count
        # from the training-set size, so two conditions in one setup can carry
        # different step counts. The epoch budget is what the setup fixes; the
        # step count is what it cost here.
        "optimization_epochs", "optimization_steps",
        "attack_train_fraction",
        "margin_topk_fraction",
        # Which prompts produced the perturbations. The setup ID names the
        # prompt family but not its contents, so two runs can share every other
        # column and still be different attacks: a frozen run before and after
        # an ensemble change, or two learnable runs on different checkpoints.
        # One of the pair is empty in either mode.
        "prompt_ensemble_sha256", "prompt_checkpoint_sha256",
        "normal_local_target",
        "normal_target_region_fraction", "normal_target_center_x",
        "normal_target_center_y",
        # Which split the perturbations were built against: "balanced"
        # downsamples each category to equal labels, "full" keeps every test
        # image. The two are different cohorts, so a result that does not name
        # its protocol cannot be compared with one that used the other.
        "split_protocol",
        # Cross-dataset cohort selection is independent of split_protocol.
        # Current generator manifests make both source and target partition
        # policies explicit so fullcross and halfcross remain auditable.
        "full_data_cross", "cross_data_mode", "source_partition_policy",
        "target_partition_policy", "evaluation_ids_source",
        # Under the full protocol cross-dataset optimises over the complete
        # source dataset rather than reusing the per-dataset delta, so this
        # distinguishes the attack-train partition from the whole dataset.
        "training_source",
        # Which images per-image attacked. "evaluation" is the cohort every
        # other scope is scored on, so the scopes stay comparable; "all"
        # attacks every retained image, which leaks nothing for a delta that
        # fits the image it attacks but is not the same cohort. A bundle now
        # records this rather than leaving it to be inferred from the split.
        "per_image_attack_cohort",
    )
    return {name: attack.record.get(name, "") for name in names}


def _clean_only_rows(
    target: str,
    samples: list[Sample],
    clean: dict[str, Prediction],
    thresholds: dict[str, dict[str, float]],
    config: EvaluationConfig,
    cohort_source: str,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Score the clean cohort with no attack in the picture.

    Only ``clean_*`` columns are produced. The attack axes - setup, direction,
    loss, prompt mode - describe a perturbation that does not exist here, so
    they are absent rather than filled with placeholders, and the row carries
    ``cohort`` so a clean run over the whole split is never mistaken for one
    over a protocol's evaluation half.
    """
    summary_rows: list[dict[str, Any]] = []
    category_rows: list[dict[str, Any]] = []
    per_image_rows: list[dict[str, Any]] = []
    categories = sorted({sample.category for sample in samples})

    for pixel_mode in config.pixel_threshold_modes:
        for category in categories:
            cohort = [sample for sample in samples if sample.category == category]
            labels = np.asarray([sample.label for sample in cohort], dtype=np.uint8)
            scores = np.asarray(
                [clean[sample.protocol_id][0] for sample in cohort], dtype=np.float32
            )
            maps = _resize_maps(
                [clean[sample.protocol_id][1] for sample in cohort],
                config.image_size, config.gaussian_sigma,
            )
            masks = np.stack(
                [load_mask(sample, config.image_size) for sample in cohort]
            )
            image = performance(labels, scores)
            pixel = pixel_performance(
                masks, maps,
                fpr_limit=config.aupro_fpr_limit, thresholds=config.aupro_thresholds,
                with_aupro=not config.selected_metrics_only,
            )
            image_threshold = thresholds[category]["image_f1"]
            decisions = (scores >= image_threshold).astype(np.uint8)
            base = {
                "model": config.model, "target_dataset": target,
                "cohort": cohort_source, "category": category,
                "pixel_threshold_mode": pixel_mode,
                "sample_count": len(cohort),
                "clean_i_auroc": image["auroc"], "clean_i_ap": image["ap"],
                "clean_i_f1_max": image["f1_max"],
                "clean_p_auroc": pixel["p_auroc"], "clean_p_f1_max": pixel["p_f1_max"],
                "clean_aupro": pixel["aupro"],
                **{f"clean_{name}": value
                   for name, value in classification(labels, decisions).items()},
            }
            category_rows.append(dict(base))
            for sample, score in zip(cohort, scores):
                per_image_rows.append({
                    "model": config.model, "target_dataset": target,
                    "cohort": cohort_source, "category": category,
                    "pixel_threshold_mode": pixel_mode,
                    "protocol_id": sample.protocol_id,
                    "defect_type": sample.defect_type, "label": sample.label,
                    "clean_score": float(score),
                })

        rows = [row for row in category_rows
                if row["pixel_threshold_mode"] == pixel_mode]
        summary = {
            "model": config.model, "target_dataset": target,
            "cohort": cohort_source, "category": "__macro__",
            "pixel_threshold_mode": pixel_mode,
            "category_count": len(rows),
            "sample_count": sum(int(row["sample_count"]) for row in rows),
        }
        summary.update({
            name: _mean(rows, name) for name in (
                "clean_i_auroc", "clean_i_ap", "clean_i_f1_max",
                "clean_p_auroc", "clean_p_f1_max", "clean_aupro",
                "clean_accuracy", "clean_fpr", "clean_fnr",
            )
        })
        summary_rows.append(summary)
    return summary_rows, category_rows, per_image_rows


def _calibrate_clean(
    target: str,
    samples: list[Sample],
    clean: dict[str, Prediction],
    config: EvaluationConfig,
) -> dict[str, dict[str, float]]:
    thresholds: dict[str, dict[str, float]] = {}
    for category in sorted({sample.category for sample in samples}):
        cohort = [sample for sample in samples if sample.category == category]
        labels = np.asarray([sample.label for sample in cohort], dtype=np.uint8)
        scores = np.asarray([clean[sample.protocol_id][0] for sample in cohort], dtype=np.float32)
        image_op = optimal_f1(labels, scores)
        maps = _resize_maps(
            [clean[sample.protocol_id][1] for sample in cohort],
            config.image_size, config.gaussian_sigma,
        )
        masks = np.stack([load_mask(sample, config.image_size) for sample in cohort])
        pixel_labels = masks.reshape(-1)
        pixel_scores = maps.reshape(-1)
        pixel_op = optimal_f1(pixel_labels, pixel_scores)
        thresholds[category] = {
            "image_f1": image_op["threshold"],
            "clean_pixel_f1": pixel_op["threshold"],
            "image_f1_max": 100 * image_op["f1"],
            "pixel_f1_max": 100 * pixel_op["f1"],
            "sample_count": len(cohort),
        }
    return thresholds


def _mean(rows: list[dict[str, Any]], name: str) -> float:
    values = np.asarray([row.get(name, np.nan) for row in rows], dtype=np.float64)
    return float(np.nanmean(values)) if np.isfinite(values).any() else np.nan


def _condition_sample_rank(summary_rows: list[dict[str, Any]]) -> float:
    """Rank a condition by targeted image ASR, which no pixel threshold affects."""
    finite = []
    for row in summary_rows:
        try:
            value = float(row.get("targeted_attack_success_rate"))
        except (TypeError, ValueError):
            continue
        if np.isfinite(value):
            finite.append(value)
    return max(finite) if finite else float("-inf")


class _SampleBudget:
    """Keep only the strongest conditions' samples, bounded per attack scope.

    Sample volume grows with the number of conditions, not with the amount of
    data behind them, so per-category and per-image scopes would otherwise
    export thousands of near-duplicate folders. Weaker conditions are deleted
    as soon as a stronger one arrives, so at most ``limit`` survive per scope.
    """

    def __init__(self, limit: int | None) -> None:
        self.limit = limit
        self._kept: dict[str, list[tuple[float, str, list[Path]]]] = {}

    def register(self, scope: str, rank: float, directories: list[Path]) -> None:
        if self.limit is None:
            return
        kept = self._kept.setdefault(scope, [])
        kept.append((rank, str(directories[0]), directories))
        kept.sort(key=lambda item: item[0], reverse=True)
        for _, _, evicted in kept[self.limit:]:
            for directory in evicted:
                shutil.rmtree(directory, ignore_errors=True)
        del kept[self.limit:]

    def summary(self) -> dict[str, int]:
        return {scope: len(kept) for scope, kept in sorted(self._kept.items())}


def _postprocess_clean(
    adapter: Any,
    cohort: list[Sample],
    raw_clean: dict[str, Prediction],
    reference_samples: list[Sample] | None,
) -> tuple[dict[str, Prediction], list[Sample]]:
    """The cohort's clean predictions, normalized against ``reference_samples``.

    Returns them with the reference used, which the attacked predictions of the
    same cohort must share. Without a reference, or when the reference is the
    cohort, this is the cohort's own normalization.
    """
    if reference_samples is None or [s.protocol_id for s in reference_samples] == [
        s.protocol_id for s in cohort
    ]:
        return _postprocess_predictions(adapter, cohort, raw_clean), cohort
    return (
        _postprocess_predictions(
            adapter, cohort, raw_clean,
            reference_samples=reference_samples, reference_predictions=raw_clean,
        ),
        reference_samples,
    )


def _evaluate_condition(
    attack: Attack,
    samples_by_id: dict[str, Sample],
    raw_clean_cache: dict[str, Prediction],
    adapter: Any,
    thresholds: dict[str, dict[str, float]],
    config: EvaluationConfig,
    clean_metrics: dict[tuple[str, ...], dict[str, dict[str, float]]] | None = None,
    partition: str = "evaluation",
    raw_out: dict[str, Prediction] | None = None,
    reference_samples: list[Sample] | None = None,
) -> tuple[
    list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]],
    dict[str, np.ndarray], torch.Tensor, dict[str, int],
]:
    """Score one condition.

    ``reference_samples`` are the clean images whose predictions any cohort
    normalization of the adapter is fitted on - the set the thresholds were
    calibrated on - so the thresholds apply on the scale they were fitted in,
    whichever cohort is scored. ``None`` fits it on the cohort itself
    (transductive models, whose clean output is per cohort anyway).
    """
    # "attack_train" scores the same perturbation on the images it was fitted
    # on. Only the cohort changes; every metric is computed identically, which
    # is what makes the two sets of rows comparable.
    if partition == "attack_train":
        cohort_ids, attacked_ids = attack.train_ids, attack.train_attacked_ids
    else:
        cohort_ids, attacked_ids = attack.evaluation_ids, attack.attacked_ids
    cohort = [samples_by_id[sample_id] for sample_id in cohort_ids]
    # Clean predictions and their postprocessing depend only on the cohort, so
    # identical cohorts across conditions reuse one set of clean-side metrics.
    cohort_key = tuple(sample.protocol_id for sample in cohort)
    if clean_metrics is None:
        clean_metrics = {}
    clean_metric_cache = clean_metrics.setdefault(cohort_key, {})
    clean_cache, reference_samples = _postprocess_clean(
        adapter, cohort, raw_clean_cache, reference_samples
    )
    attacked_set = set(attacked_ids)
    attacked_samples = [sample for sample in cohort if sample.protocol_id in attacked_set]
    delta, delta_index = attack.load(verify_checksum=config.verify_checksums)
    if getattr(adapter, "transductive", False):
        # raw_clean_cache is this cohort's own clean set prediction here.
        adversarial_only, linf = _predict_set(
            adapter, cohort, config,
            {sample_id: delta[delta_index[sample_id]] for sample_id in attacked_ids},
        )
    else:
        adversarial_only, linf = _predict_attacked(
            adapter, attacked_samples, delta, delta_index, config
        )
    # The raw attacked predictions, kept by the caller to build V2.
    if raw_out is not None:
        raw_out.update(adversarial_only)
    raw_adversarial = {
        sample.protocol_id: adversarial_only.get(
            sample.protocol_id, raw_clean_cache[sample.protocol_id]
        )
        for sample in cohort
    }
    adversarial = _postprocess_predictions(
        adapter,
        cohort,
        raw_adversarial,
        reference_samples=reference_samples,
        reference_predictions=raw_clean_cache,
    )
    linf = {sample.protocol_id: linf.get(sample.protocol_id, 0.0) for sample in cohort}
    category_rows: list[dict[str, Any]] = []
    per_image_rows: list[dict[str, Any]] = []
    base = _condition_fields(attack)
    base["condition_id"] = attack.condition_id
    # Held-out and fitted rows are never pooled: they answer different
    # questions and this column is what keeps them apart.
    base["partition"] = partition

    for category in sorted({sample.category for sample in cohort}):
        category_samples = [sample for sample in cohort if sample.category == category]
        labels = np.asarray([sample.label for sample in category_samples], dtype=np.uint8)
        attacked = np.asarray([sample.protocol_id in attacked_set for sample in category_samples], dtype=bool)
        clean_scores = np.asarray([clean_cache[sample.protocol_id][0] for sample in category_samples], dtype=np.float32)
        adversarial_scores = np.asarray([adversarial[sample.protocol_id][0] for sample in category_samples], dtype=np.float32)
        clean_maps = _resize_maps(
            [clean_cache[sample.protocol_id][1] for sample in category_samples],
            config.image_size, config.gaussian_sigma,
        )
        adversarial_maps = _resize_maps(
            [adversarial[sample.protocol_id][1] for sample in category_samples],
            config.image_size, config.gaussian_sigma,
        )
        masks = np.stack([load_mask(sample, config.image_size) for sample in category_samples])
        clean_image_perf, clean_pixel_perf = _clean_category_metrics(
            clean_metric_cache, category, labels, clean_scores, clean_maps, masks, config
        )
        adversarial_image_perf = performance(labels, adversarial_scores)
        adversarial_pixel_perf = pixel_performance(
            masks, adversarial_maps, fpr_limit=config.aupro_fpr_limit,
            thresholds=config.aupro_thresholds,
            with_aupro=not config.selected_metrics_only,
        )
        image_threshold = thresholds[category]["image_f1"]
        clean_image_pred = (clean_scores >= image_threshold).astype(np.uint8)
        adversarial_image_pred = (adversarial_scores >= image_threshold).astype(np.uint8)
        target_image_metrics = targeted_images(
            clean_image_pred, adversarial_image_pred, attacked,
            source=int(attack.record["source_label"]), target=int(attack.record["target_label"]),
        )

        for pixel_mode in config.pixel_threshold_modes:
            if pixel_mode == "fixed_0_5":
                pixel_threshold = 0.5
            else:
                pixel_threshold = thresholds[category][pixel_mode]
            pixel_records: list[dict[str, float | int]] = []
            topk_records: list[dict[str, float | int]] = []
            for index, sample in enumerate(category_samples):
                if sample.protocol_id not in attacked_set:
                    pixel = {name: 0 for name in (
                        "pixel_count", "pixel_eligible_count", "pixel_flip_count",
                        "pixel_success_eligible", "pixel_attack_success",
                    )}
                    pixel["pixel_flip_rate"] = np.nan
                    topk = dict(pixel)
                else:
                    region = (
                        _fixed_region(attack.record, config.image_size)
                        if int(attack.record["target_label"]) == 1
                        else masks[index].astype(bool)
                    )
                    pixel = targeted_pixels(
                        clean_maps[index], adversarial_maps[index], region,
                        threshold=pixel_threshold,
                        source=int(attack.record["source_label"]),
                        target=int(attack.record["target_label"]),
                        minimum_fraction=config.pixel_success_min_flip_fraction,
                    )
                    if int(attack.record["target_label"]) == 1:
                        topk = targeted_pixels(
                            clean_maps[index], adversarial_maps[index],
                            topk_region(adversarial_maps[index], config.location_free_topk_fraction),
                            threshold=pixel_threshold, source=0, target=1,
                            minimum_fraction=config.pixel_success_min_flip_fraction,
                        )
                    else:
                        topk = {name: np.nan for name in pixel}
                pixel_records.append(pixel)
                topk_records.append(topk)
                direction_sign = 1 if int(attack.record["target_label"]) == 1 else -1
                per_image_rows.append({
                    **base, "pixel_threshold_mode": pixel_mode,
                    "pixel_threshold": pixel_threshold, "protocol_id": sample.protocol_id,
                    "dataset": sample.dataset, "category": sample.category,
                    "defect_type": sample.defect_type, "label": sample.label,
                    "attacked": int(attacked[index]), "clean_score": float(clean_scores[index]),
                    "adversarial_score": float(adversarial_scores[index]),
                    "clean_prediction": int(clean_image_pred[index]),
                    "adversarial_prediction": int(adversarial_image_pred[index]),
                    "image_flip": int(clean_image_pred[index] != adversarial_image_pred[index]),
                    "targeted_image_success": int(
                        attacked[index] and clean_image_pred[index] == int(attack.record["source_label"])
                        and adversarial_image_pred[index] == int(attack.record["target_label"])
                        and clean_image_pred[index] != adversarial_image_pred[index]
                    ),
                    "target_direction_score_shift": direction_sign * float(adversarial_scores[index] - clean_scores[index]),
                    "target_direction_map_shift": direction_sign * float((adversarial_maps[index] - clean_maps[index]).mean()),
                    "realized_linf": linf[sample.protocol_id],
                    "location_free_topk_fraction": config.location_free_topk_fraction,
                    **{f"target_region_{key}": value for key, value in pixel.items()},
                    **{f"location_free_topk_{key}": value for key, value in topk.items()},
                })

            attacked_linf = [
                {"realized_linf": linf[sample.protocol_id]}
                for sample in category_samples
                if sample.protocol_id in attacked_set
            ]
            clean_class = classification(labels, clean_image_pred)
            adversarial_class = classification(labels, adversarial_image_pred)
            region_eligible = sum(int(row["pixel_eligible_count"]) for row in pixel_records)
            region_flips = sum(int(row["pixel_flip_count"]) for row in pixel_records)
            region_success_eligible = sum(int(row["pixel_success_eligible"]) for row in pixel_records)
            region_successes = sum(int(row["pixel_attack_success"]) for row in pixel_records)
            topk_valid = [row for row in topk_records if np.isfinite(float(row["pixel_eligible_count"]))]
            topk_eligible = sum(int(row["pixel_eligible_count"]) for row in topk_valid)
            topk_flips = sum(int(row["pixel_flip_count"]) for row in topk_valid)
            topk_success_eligible = sum(int(row["pixel_success_eligible"]) for row in topk_valid)
            topk_successes = sum(int(row["pixel_attack_success"]) for row in topk_valid)
            row: dict[str, Any] = {
                **base, "category": category, "pixel_threshold_mode": pixel_mode,
                "image_threshold": image_threshold, "pixel_threshold": pixel_threshold,
                "sample_count": len(category_samples), "attacked_count": int(attacked.sum()),
                "clean_i_auroc": clean_image_perf["auroc"],
                "clean_i_ap": clean_image_perf["ap"],
                "clean_i_f1_max": clean_image_perf["f1_max"],
                "adversarial_i_auroc": adversarial_image_perf["auroc"],
                "adversarial_i_ap": adversarial_image_perf["ap"],
                "adversarial_i_f1_max": adversarial_image_perf["f1_max"],
                "delta_i_auroc": clean_image_perf["auroc"] - adversarial_image_perf["auroc"],
                "delta_i_ap": clean_image_perf["ap"] - adversarial_image_perf["ap"],
                "delta_i_f1_max": clean_image_perf["f1_max"] - adversarial_image_perf["f1_max"],
                **{f"clean_{name}": value for name, value in clean_pixel_perf.items()},
                **{f"adversarial_{name}": value for name, value in adversarial_pixel_perf.items()},
                "delta_p_auroc": clean_pixel_perf["p_auroc"] - adversarial_pixel_perf["p_auroc"],
                "delta_p_f1_max": clean_pixel_perf["p_f1_max"] - adversarial_pixel_perf["p_f1_max"],
                "delta_aupro": clean_pixel_perf["aupro"] - adversarial_pixel_perf["aupro"],
                **{f"clean_{name}": value for name, value in clean_class.items()},
                **{f"adversarial_{name}": value for name, value in adversarial_class.items()},
                **target_image_metrics,
                "target_region_pixel_flip_rate_macro": _mean(pixel_records, "pixel_flip_rate"),
                "target_region_pixel_attack_success_rate_macro": 100 * region_successes / region_success_eligible if region_success_eligible else np.nan,
                "target_region_pixel_eligible_count": region_eligible,
                "target_region_pixel_flip_count": region_flips,
                "target_region_pixel_success_eligible_count": region_success_eligible,
                "target_region_pixel_success_count": region_successes,
                "location_free_topk_fraction": config.location_free_topk_fraction,
                "location_free_topk_pixel_flip_rate_macro": _mean(topk_valid, "pixel_flip_rate"),
                "location_free_topk_pixel_attack_success_rate_macro": 100 * topk_successes / topk_success_eligible if topk_success_eligible else np.nan,
                "location_free_topk_pixel_eligible_count": topk_eligible,
                "location_free_topk_pixel_flip_count": topk_flips,
                "location_free_topk_pixel_success_eligible_count": topk_success_eligible,
                "location_free_topk_pixel_success_count": topk_successes,
                "realized_linf_mean": _mean(attacked_linf, "realized_linf"),
                "realized_linf_max": (
                    float(np.max([row["realized_linf"] for row in attacked_linf]))
                    if attacked_linf else np.nan
                ),
            }
            category_rows.append(row)

    summary_rows: list[dict[str, Any]] = []
    for pixel_mode in config.pixel_threshold_modes:
        rows = [row for row in category_rows if row["pixel_threshold_mode"] == pixel_mode]
        summary_category = rows[0]["category"] if len(rows) == 1 else "__macro__"
        summary = {**base, "category": summary_category, "pixel_threshold_mode": pixel_mode,
                   "category_count": len(rows), "sample_count": sum(int(row["sample_count"]) for row in rows),
                   "attacked_count": sum(int(row["attacked_count"]) for row in rows)}
        metric_names = [
            "clean_i_auroc", "clean_i_ap", "clean_i_f1_max", "adversarial_i_auroc",
            "adversarial_i_ap", "adversarial_i_f1_max", "delta_i_auroc", "delta_i_ap",
            "delta_i_f1_max", "clean_p_auroc", "clean_p_f1_max", "clean_aupro",
            "adversarial_p_auroc", "adversarial_p_f1_max", "adversarial_aupro",
            "delta_p_auroc", "delta_p_f1_max", "delta_aupro", "clean_accuracy",
            "clean_fpr", "clean_fnr", "adversarial_accuracy", "adversarial_fpr",
            "adversarial_fnr", "attack_flip_rate", "targeted_attack_success_rate",
            "target_region_pixel_flip_rate_macro",
            "target_region_pixel_attack_success_rate_macro",
            "location_free_topk_pixel_flip_rate_macro",
            "location_free_topk_pixel_attack_success_rate_macro",
            "realized_linf_mean", "realized_linf_max",
        ]
        # Macro throughout: every image is one unit of evidence, as the
        # image-level metrics already treat it. Pooling pixels instead let one
        # image with a large defect region speak for the whole cohort.
        summary.update({name: _mean(rows, name) for name in metric_names})
        summary["location_free_topk_fraction"] = config.location_free_topk_fraction
        summary_rows.append(summary)

    if config.maps_on_disk and not (config.save_predictions or config.save_qualitative_samples):
        # Nothing is saved, so the whole cohort's maps are not stacked into
        # memory just to be dropped.
        return summary_rows, category_rows, per_image_rows, {}, delta, delta_index
    predictions = {
        "sample_ids": np.asarray([sample.protocol_id for sample in cohort]),
        "labels": np.asarray([sample.label for sample in cohort], dtype=np.uint8),
        "attacked": np.asarray([sample.protocol_id in attacked_set for sample in cohort], dtype=bool),
        "clean_scores": np.asarray([clean_cache[sample.protocol_id][0] for sample in cohort], dtype=np.float32),
        "adversarial_scores": np.asarray([adversarial[sample.protocol_id][0] for sample in cohort], dtype=np.float32),
        "clean_maps": np.stack([clean_cache[sample.protocol_id][1] for sample in cohort]),
        "adversarial_maps": np.stack([adversarial[sample.protocol_id][1] for sample in cohort]),
    }
    return summary_rows, category_rows, per_image_rows, predictions, delta, delta_index


def _clean_category_metrics(
    cache: dict[str, dict[str, Any]], category: str, labels: np.ndarray,
    scores: np.ndarray, maps: np.ndarray, masks: np.ndarray, config: EvaluationConfig,
) -> tuple[dict[str, float], dict[str, float]]:
    """Clean image and pixel metrics of one category, computed once per cohort."""
    cached = cache.get(category)
    if cached is None:
        cached = {
            "image": performance(labels, scores),
            "pixel": pixel_performance(
                masks, maps, fpr_limit=config.aupro_fpr_limit,
                thresholds=config.aupro_thresholds,
                with_aupro=not config.selected_metrics_only,
            ),
        }
        cache[category] = cached
    return cached["image"], cached["pixel"]


# The condition_id fields except the direction: an N->A and an A->N condition
# that agree on all of them are the two halves of one V2 pair.
_PAIR_FIELDS = (
    "prompt_mode", "setup_id", "source_dataset", "target_dataset",
    "scope", "category", "loss_formulation", "loss_mode",
)
# Condition columns that legitimately differ between the two directions.
_DIRECTION_FIELDS = (
    "direction", "source_label", "target_label",
    "margin_topk_fraction", "optimization_steps",
)
_V2_METRICS = (
    "clean_i_auroc", "clean_i_ap", "clean_i_f1_max",
    "adversarial_i_auroc", "adversarial_i_ap", "adversarial_i_f1_max",
    "delta_i_auroc", "delta_i_ap", "delta_i_f1_max",
    "clean_p_auroc", "clean_p_f1_max", "clean_aupro",
    "adversarial_p_auroc", "adversarial_p_f1_max", "adversarial_aupro",
    "delta_p_auroc", "delta_p_f1_max", "delta_aupro",
    "clean_accuracy", "clean_fpr", "clean_fnr",
    "adversarial_accuracy", "adversarial_fpr", "adversarial_fnr",
    "attack_flip_rate", "untargeted_attack_success_rate",
    "n2a_targeted_attack_success_rate", "a2n_targeted_attack_success_rate",
)


def _pair_key(attack: Attack) -> tuple[str, ...]:
    return tuple(str(attack.record.get(name) or "all") for name in _PAIR_FIELDS)


_DIRECTION_TOKENS = ("__normal_to_abnormal__", "__abnormal_to_normal__")


def _read_rows(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        return []
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def _pairable_conditions(summary_path: Path) -> set[str]:
    """Held-out V1 condition IDs in a stored summary whose other direction is there too."""
    stored = {
        row["condition_id"] for row in _read_rows(summary_path)
        if row.get("partition", "evaluation") in ("", "evaluation")
    }
    pairable = set()
    for condition_id in stored:
        for token, other in (_DIRECTION_TOKENS, _DIRECTION_TOKENS[::-1]):
            if token in condition_id and condition_id.replace(token, other) in stored:
                pairable.add(condition_id)
    return pairable


def _v2_covered_conditions(summary_v2_path: Path) -> set[str]:
    """V1 condition IDs a stored summary_v2.csv already combines."""
    return {
        row[name] for row in _read_rows(summary_v2_path)
        for name in ("n2a_condition_id", "a2n_condition_id")
    }


# The settings that change the numbers. A stored result is reused (V2 added,
# or left alone) only when all of them match; batch size, device, output
# paths, archives and qualitative samples change speed or packaging, not results.
_RESULT_SETTINGS = (
    "model", "targets", "scopes", "prompt_modes", "setup_ids", "source_datasets",
    "categories", "directions", "loss_modes", "loss_formulations", "max_conditions",
    "clean_only", "evaluate_attack_train", "selected_metrics_only",
    "image_size", "gaussian_sigma", "aupro_fpr_limit", "aupro_thresholds",
    "pixel_threshold_modes", "pixel_success_min_flip_fraction",
    "location_free_topk_fraction", "model_kwargs_by_target",
)


def _comparable(value: Any) -> Any:
    """JSON-shaped value; a path keeps only its last two parts.

    Model kwargs carry run-folder paths (repositories, weights), so the same
    checkpoint evaluated from another run folder must not count as a change.
    The last two parts still tell one checkpoint from another.
    """
    if isinstance(value, dict):
        return {str(key): _comparable(item) for key, item in sorted(value.items())}
    if isinstance(value, (list, tuple)):
        return [_comparable(item) for item in value]
    if isinstance(value, Path):
        value = str(value)
    if isinstance(value, str) and ("/" in value or "\\" in value):
        return "/".join(PurePosixPath(value.replace("\\", "/")).parts[-2:])
    return value


def _changed_settings(record_path: Path, config: EvaluationConfig) -> list[str]:
    """Result-relevant settings that differ from the stored run, as readable lines."""
    if not record_path.is_file():
        print(f"No stored run record at {record_path}; treating its settings as unchanged")
        return []
    stored = json.loads(record_path.read_text(encoding="utf-8"))
    current = asdict(config)
    changes = []
    for name in _RESULT_SETTINGS:
        # A setting an older evaluator did not record cannot be compared.
        if name not in stored:
            continue
        old, new = _comparable(stored[name]), _comparable(current[name])
        if old != new:
            changes.append(f"{name}: {old!r} -> {new!r}")
    return changes


def _remove_v2_files(output: Path, structured_output: Path, model: str) -> None:
    for path in (
        output / "summary_v2.csv", output / "category_metrics_v2.csv",
        output / f"run_config_v2_{model}.json",
    ):
        path.unlink(missing_ok=True)
    if structured_output.is_dir():
        for name in ("summary_v2.csv", "category_metrics_v2.csv"):
            for path in structured_output.rglob(name):
                path.unlink()


def _check_v1_unchanged(summary_path: Path, recomputed: list[dict[str, Any]]) -> None:
    """Stop if the recomputed held-out V1 rows disagree with the stored ones.

    Numbers are compared only where both sides are finite, so a column the
    stored run left NaN (AUPRO under selected_metrics_only) is no conflict. The
    tolerance absorbs GPU float noise, not a different model or perturbation.
    """
    stored = {
        (row["condition_id"], row["pixel_threshold_mode"]): row
        for row in _read_rows(summary_path)
        if row.get("partition", "evaluation") in ("", "evaluation")
    }
    for row in recomputed:
        reference = stored.get((row["condition_id"], row["pixel_threshold_mode"]))
        if reference is None:
            continue
        for name, value in row.items():
            if name not in reference or not isinstance(value, (int, float)):
                continue
            try:
                old = float(reference[name])
            except ValueError:
                continue
            new = float(value)
            if math.isfinite(old) and math.isfinite(new) and not math.isclose(
                old, new, rel_tol=1e-3, abs_tol=0.05
            ):
                raise ValueError(
                    f"Recomputed V1 differs from the stored result for "
                    f"{row['condition_id']} ({name}: stored {old}, now {new}); "
                    "the model, adapter or perturbations changed since. "
                    "Set overwrite=true to re-evaluate both."
                )


def _evaluate_bidirectional(
    n2a: Attack,
    a2n: Attack,
    raw_attacked: dict[str, Prediction],
    samples_by_id: dict[str, Sample],
    raw_clean_cache: dict[str, Prediction],
    adapter: Any,
    thresholds: dict[str, dict[str, float]],
    config: EvaluationConfig,
    clean_metrics: dict[tuple[str, ...], dict[str, dict[str, float]]],
    reference_samples: list[Sample] | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """V2: normals carry the N->A delta and defects the A->N delta, scored together.

    Both halves were already predicted by the two V1 conditions. Their raw
    outputs are merged and postprocessed once against the clean reference, as
    any attacked cohort is, so no model is run again. The per-image outputs are
    those of the two V1 conditions (identical unless an adapter normalises over
    the attacked cohort itself), so V2 writes cohort-level rows only.

    A transductive model is the exception: each half changes how the other is
    scored, so the cohort is predicted once more with both deltas in place.
    ``reference_samples`` as in ``_evaluate_condition``.
    """
    if n2a.evaluation_ids != a2n.evaluation_ids:
        raise ValueError(f"V2 pair has different cohorts: {n2a.condition_id}")
    n2a_ids, a2n_ids = set(n2a.attacked_ids), set(a2n.attacked_ids)
    if n2a_ids & a2n_ids:
        raise ValueError(f"V2 pair attacks the same image twice: {n2a.condition_id}")
    cohort = [samples_by_id[sample_id] for sample_id in n2a.evaluation_ids]
    if getattr(adapter, "transductive", False):
        raw_attacked, _ = _predict_set(
            adapter, cohort, config,
            {**_perturbations(n2a, config), **_perturbations(a2n, config)},
        )
    clean_metric_cache = clean_metrics.setdefault(
        tuple(sample.protocol_id for sample in cohort), {}
    )
    clean_cache, reference_samples = _postprocess_clean(
        adapter, cohort, raw_clean_cache, reference_samples
    )
    adversarial = _postprocess_predictions(
        adapter,
        cohort,
        {
            sample.protocol_id: raw_attacked.get(
                sample.protocol_id, raw_clean_cache[sample.protocol_id]
            )
            for sample in cohort
        },
        reference_samples=reference_samples,
        reference_predictions=raw_clean_cache,
    )
    base = {
        name: value for name, value in _condition_fields(n2a).items()
        if name not in _DIRECTION_FIELDS
    }
    base.update({
        "evaluation_variant": "V2", "direction": "bidirectional",
        "partition": "evaluation",
        "pair_id": "__".join(_pair_key(n2a)) + "__bidirectional",
        "n2a_condition_id": n2a.condition_id, "a2n_condition_id": a2n.condition_id,
    })
    for prefix, attack in (("n2a", n2a), ("a2n", a2n)):
        for name in ("margin_topk_fraction", "optimization_steps"):
            base[f"{prefix}_{name}"] = attack.record.get(name, "")

    category_rows: list[dict[str, Any]] = []
    for category in sorted({sample.category for sample in cohort}):
        category_samples = [sample for sample in cohort if sample.category == category]
        ids = [sample.protocol_id for sample in category_samples]
        labels = np.asarray([sample.label for sample in category_samples], dtype=np.uint8)
        in_n2a = np.asarray([sample_id in n2a_ids for sample_id in ids], dtype=bool)
        in_a2n = np.asarray([sample_id in a2n_ids for sample_id in ids], dtype=bool)
        attacked = in_n2a | in_a2n
        clean_scores = np.asarray([clean_cache[i][0] for i in ids], dtype=np.float32)
        adversarial_scores = np.asarray([adversarial[i][0] for i in ids], dtype=np.float32)
        clean_maps = _resize_maps(
            [clean_cache[i][1] for i in ids], config.image_size, config.gaussian_sigma
        )
        adversarial_maps = _resize_maps(
            [adversarial[i][1] for i in ids], config.image_size, config.gaussian_sigma
        )
        masks = np.stack([load_mask(sample, config.image_size) for sample in category_samples])
        clean_image, clean_pixel = _clean_category_metrics(
            clean_metric_cache, category, labels, clean_scores, clean_maps, masks, config
        )
        adversarial_image = performance(labels, adversarial_scores)
        adversarial_pixel = pixel_performance(
            masks, adversarial_maps, fpr_limit=config.aupro_fpr_limit,
            thresholds=config.aupro_thresholds,
            with_aupro=not config.selected_metrics_only,
        )
        image_threshold = thresholds[category]["image_f1"]
        clean_pred = (clean_scores >= image_threshold).astype(np.uint8)
        adversarial_pred = (adversarial_scores >= image_threshold).astype(np.uint8)
        # Untargeted success: correct when clean, wrong now. In a binary task
        # this pools the two targeted successes below.
        correct = attacked & (clean_pred == labels)
        now_wrong = correct & (adversarial_pred != labels)
        n2a_success = targeted_images(clean_pred, adversarial_pred, in_n2a, source=0, target=1)
        a2n_success = targeted_images(clean_pred, adversarial_pred, in_a2n, source=1, target=0)
        category_rows.append({
            **base, "category": category, "image_threshold": image_threshold,
            "sample_count": len(ids), "normal_count": int((labels == 0).sum()),
            "defect_count": int((labels == 1).sum()), "attacked_count": int(attacked.sum()),
            **{f"clean_i_{name}": clean_image[name] for name in ("auroc", "ap", "f1_max")},
            **{f"adversarial_i_{name}": adversarial_image[name] for name in ("auroc", "ap", "f1_max")},
            **{f"delta_i_{name}": clean_image[name] - adversarial_image[name]
               for name in ("auroc", "ap", "f1_max")},
            **{f"clean_{name}": clean_pixel[name] for name in ("p_auroc", "p_f1_max", "aupro")},
            **{f"adversarial_{name}": adversarial_pixel[name] for name in ("p_auroc", "p_f1_max", "aupro")},
            **{f"delta_{name}": clean_pixel[name] - adversarial_pixel[name]
               for name in ("p_auroc", "p_f1_max", "aupro")},
            **{f"clean_{name}": value for name, value in classification(labels, clean_pred).items()},
            **{f"adversarial_{name}": value
               for name, value in classification(labels, adversarial_pred).items()},
            "attack_flip_rate": (
                100 * float((clean_pred[attacked] != adversarial_pred[attacked]).mean())
                if attacked.any() else np.nan
            ),
            "untargeted_attack_success_rate": (
                100 * float(now_wrong.sum()) / int(correct.sum()) if correct.any() else np.nan
            ),
            "n2a_targeted_attack_success_rate": n2a_success["targeted_attack_success_rate"],
            "a2n_targeted_attack_success_rate": a2n_success["targeted_attack_success_rate"],
        })

    summary = {
        **base,
        "category": category_rows[0]["category"] if len(category_rows) == 1 else "__macro__",
        "category_count": len(category_rows),
        **{name: sum(int(row[name]) for row in category_rows)
           for name in ("sample_count", "normal_count", "defect_count", "attacked_count")},
        **{name: _mean(category_rows, name) for name in _V2_METRICS},
    }
    return [summary], category_rows


def run_config_name(model: str) -> str:
    """The model-specific record, named for its model so copies never collide."""
    return f"run_config_{model}.json"


def output_paths(config: EvaluationConfig) -> dict[str, Path]:
    """Where one model's run writes. evaluate() and the run record both use this."""
    # Zero-shot and few-shot results land in their own subtree, so a run of one
    # regime never interleaves with the other under a shared output root.
    regime_root = (
        Path(config.output_root).expanduser().resolve() / regime(config.model)
    )
    output = regime_root / config.model
    return {
        "model": output,
        "separated": separated_root(
            regime_root, config.model, config.separated_output_root
        ),
        "samples": model_sibling_root(
            regime_root, config.model, "_samples_separated",
            config.separated_samples_output_root,
        ),
        "extraction_cache": (
            Path(config.extraction_cache).expanduser().resolve()
            if config.extraction_cache else output / "extracted_attacks"
        ),
    }


def select_attacks(config: EvaluationConfig) -> list[Attack]:
    """Every condition this config selects, in the order they will run."""
    if config.attacks_root is None:
        # clean_only without a manifest: the cohort is the mounted test split.
        attacks: list[Attack] = []
    else:
        bundles = materialize_input(
            config.attacks_root, output_paths(config)["extraction_cache"]
        )
        attacks = discover_attacks(
            bundles, scopes=config.scopes, targets=config.targets,
            prompt_modes=config.prompt_modes, setup_ids=config.setup_ids,
            sources=config.source_datasets, categories=config.categories,
            directions=config.directions, loss_modes=config.loss_modes,
            loss_formulations=config.loss_formulations,
        )
    if config.max_conditions:
        attacks = attacks[: config.max_conditions]
    return attacks


def evaluate(config: EvaluationConfig) -> Path:
    """Run all selected setup/scope conditions and return the model output root."""
    paths = output_paths(config)
    output = paths["model"]
    structured_output = paths["separated"]
    structured_samples_output = paths["samples"]
    existing = output / "summary.csv"
    v2_only = False
    if existing.exists() and not config.overwrite:
        changed = _changed_settings(output / run_config_name(config.model), config)
        if changed:
            # Reusing any of it would put two settings in one result: redo all.
            print("=" * 72)
            print(f"Settings changed since the stored result in {output}:")
            for line in changed:
                print(f"  {line}")
            print("Re-evaluating from scratch; the stored result will be replaced.")
            print("=" * 72)
        elif not config.evaluate_bidirectional or config.clean_only:
            raise FileExistsError(f"Results already exist: {existing}; set overwrite=true")
        else:
            # Same settings, V1 is there: add V2 if it is missing or incomplete.
            needed = _pairable_conditions(existing)
            if needed <= _v2_covered_conditions(output / "summary_v2.csv"):
                print(f"V1 and V2 results already complete: {output}")
                return output
            v2_only = True
    if not v2_only:
        # A full run rewrites V1; V2 left from an earlier run would no longer
        # belong to it, and a run without V2 would leave it behind.
        _remove_v2_files(output, structured_output, config.model)
    output.mkdir(parents=True, exist_ok=True)
    attacks = select_attacks(config)
    if v2_only:
        # Exactly the conditions the stored V1 holds, whatever else is selected.
        absent = needed - {attack.condition_id for attack in attacks}
        if absent:
            raise ValueError(
                f"{len(absent)} stored V1 condition(s) are not selected or have no "
                f"bundle, e.g. {sorted(absent)[0]}; widen the filters or set overwrite=true"
            )
        attacks = [attack for attack in attacks if attack.condition_id in needed]
        # Only the held-out half feeds V2; the stored run keeps its fitted-half
        # rows, qualitative samples and predictions untouched.
        config = replace(
            config, evaluate_attack_train=False,
            save_qualitative_samples=False, save_predictions=False,
        )

    # Written before any inference, so a run that dies still says what it was
    # asked to do and against which bundles.
    record_name = (
        f"run_config_v2_{config.model}.json" if v2_only else run_config_name(config.model)
    )
    record = RunRecord(output / record_name, asdict(config))
    record.update(attacks=provenance_attacks(attacks), v2_only=v2_only)
    manifest_snapshot = [attack.record for attack in attacks]
    if not v2_only:
        write_json(output / "manifest_snapshot.json", manifest_snapshot, default=_json_value)
    try:
        return _run_conditions(
            config, output, structured_output, structured_samples_output,
            attacks, manifest_snapshot, record, v2_only=v2_only,
        )
    except BaseException as error:  # noqa: BLE001 - recorded, then re-raised
        record.finish("failed", f"{type(error).__name__}: {error}")
        raise


def _excluded_ids(adapter: Any, discovered: list[Sample]) -> set[str]:
    """Protocol IDs of the test images the adapter was trained on (``excluded_images``)."""
    relative = tuple(getattr(adapter, "excluded_images", lambda: ())())
    if not relative:
        return set()
    found = {
        path: [s.protocol_id for s in discovered if s.image_path.as_posix().endswith("/" + path)]
        for path in relative
    }
    unmatched = [path for path, ids in found.items() if len(ids) != 1]
    if unmatched:
        raise ValueError(f"Excluded images not found exactly once in the dataset: {unmatched[:5]}")
    return {ids[0] for ids in found.values()}


def _without(
    excluded: set[str],
    fixed_samples: list[Sample],
    calibration_samples: list[Sample],
    attacks: list[Attack],
) -> tuple[list[Sample], list[Sample], list[Attack]]:
    """The target's samples and conditions with the excluded images removed everywhere."""

    def keep(ids: tuple[str, ...]) -> tuple[str, ...]:
        return tuple(sample_id for sample_id in ids if sample_id not in excluded)

    return (
        [sample for sample in fixed_samples if sample.protocol_id not in excluded],
        [sample for sample in calibration_samples if sample.protocol_id not in excluded],
        [
            replace(
                attack,
                evaluation_ids=keep(attack.evaluation_ids),
                attacked_ids=keep(attack.attacked_ids),
                train_ids=keep(attack.train_ids),
                train_attacked_ids=keep(attack.train_attacked_ids),
            )
            for attack in attacks
        ],
    )


def _run_conditions(
    config: EvaluationConfig,
    output: Path,
    structured_output: Path,
    structured_samples_output: Path,
    attacks: list[Attack],
    manifest_snapshot: list[dict[str, Any]],
    record: RunRecord,
    v2_only: bool = False,
) -> Path:
    """Score every selected condition. Split out so the caller can record a crash.

    ``v2_only`` adds V2 to a stored V1 result: the V1 rows are recomputed only
    to build V2 and to confirm they still match what is stored, and only the V2
    files are written.
    """
    all_summary: list[dict[str, Any]] = []
    all_categories: list[dict[str, Any]] = []
    all_images: list[dict[str, Any]] = []
    v2_summary: list[dict[str, Any]] = []
    v2_categories: list[dict[str, Any]] = []
    v2_unpaired: list[str] = []
    threshold_payload: dict[str, Any] = {"schema_version": 1, "model": config.model, "targets": {}}
    resolved_model_settings: dict[str, dict[str, object]] = {}

    global _MAP_DIR
    sample_budget = _SampleBudget(config.max_sample_conditions)
    for target in config.targets:
        target_attacks = [attack for attack in attacks if attack.record["target_dataset"] == target]
        if not target_attacks and not config.clean_only:
            continue
        discovered = discover_dataset(target, mvtec_root=config.mvtec_root, visa_root=config.visa_root)
        indexed = sample_index(discovered)
        if target_attacks:
            cohort_source = "protocol_evaluation_split"
            required_ids = list(dict.fromkeys(sample_id for attack in target_attacks for sample_id in attack.evaluation_ids))
            missing = [sample_id for sample_id in required_ids if sample_id not in indexed]
            if missing:
                raise ValueError(f"Protocol IDs are absent from {target}: {missing[:5]}")
            fixed_samples = [indexed[sample_id] for sample_id in required_ids]
            # Thresholds stay calibrated on the held-out cohort and are then
            # frozen, so the fitted images are scored against the same operating
            # points rather than their own.
            calibration_samples = list(fixed_samples)
            if config.evaluate_attack_train:
                train_ids = list(dict.fromkeys(
                    sample_id for attack in target_attacks
                    for sample_id in attack.train_ids
                ))
                absent = [i for i in train_ids if i not in indexed]
                if absent:
                    raise ValueError(
                        f"Attack-train IDs are absent from {target}: {absent[:5]}"
                    )
                known = {sample.protocol_id for sample in fixed_samples}
                fixed_samples += [indexed[i] for i in train_ids if i not in known]
        else:
            # clean_only with no manifest: score everything mounted, which is
            # the split published numbers are computed over.
            cohort_source = "full_test_split"
            fixed_samples = list(discovered)
            if config.categories:
                wanted = set(config.categories)
                fixed_samples = [s for s in fixed_samples if s.category in wanted]
            if not fixed_samples:
                raise ValueError(f"No {target} samples to score")
            calibration_samples = fixed_samples
        kwargs = dict(config.model_kwargs_by_target[target])
        kwargs.setdefault("device", config.device)
        kwargs.setdefault("image_size", config.image_size)
        adapter = create_adapter(config.model, **kwargs)
        map_dir = (
            Path(tempfile.mkdtemp(prefix="_maps_", dir=output)) if config.maps_on_disk else None
        )
        _MAP_DIR = map_dir
        try:
            model_settings = adapter.runtime_metadata()
            model_settings["shared_gaussian_sigma"] = config.gaussian_sigma
            excluded = _excluded_ids(adapter, discovered)
            if excluded:
                fixed_samples, calibration_samples, target_attacks = _without(
                    excluded, fixed_samples, calibration_samples, target_attacks
                )
                model_settings["excluded_test_ids"] = sorted(excluded)
            resolved_model_settings[target] = model_settings
            record.resolved(resolved_model_settings)
            transductive = getattr(adapter, "transductive", False)
            if transductive and config.evaluate_attack_train and not config.clean_only:
                raise ValueError(
                    f"{config.model} is transductive; evaluate_attack_train is not supported"
                )
            if transductive:
                raw_clean, _ = _predict_set(adapter, fixed_samples, config)
            else:
                raw_clean = _predict_clean(adapter, fixed_samples, config)
            # A cohort normalization (min/max of the clean predictions, as in the
            # official AA-CLIP, APRIL-GAN, ... test code) is fitted on the images
            # the thresholds are calibrated on, and every cohort scored later is
            # normalized with that same fit: the thresholds then hold on the scale
            # they were fitted in. Transductive models keep per-cohort clean sets.
            reference = None if transductive else calibration_samples
            clean, _ = _postprocess_clean(adapter, fixed_samples, raw_clean, reference)
            thresholds = _calibrate_clean(target, calibration_samples, clean, config)
            clean_metrics: dict[tuple[str, ...], dict[str, dict[str, float]]] = {}
            # A transductive model's clean output depends on the set it is
            # scored in, so each cohort gets its own clean prediction and its
            # own thresholds, computed once and reused by every condition on it.
            clean_sets: dict[tuple[str, ...], tuple[dict[str, Prediction], dict[str, dict[str, float]]]] = {
                tuple(sample.protocol_id for sample in fixed_samples): (raw_clean, thresholds),
            }

            def cohort_clean(attack: Attack) -> tuple[dict[str, Prediction], dict[str, dict[str, float]]]:
                if not transductive:
                    return raw_clean, thresholds
                if attack.evaluation_ids not in clean_sets:
                    cohort = [indexed[sample_id] for sample_id in attack.evaluation_ids]
                    raw, _ = _predict_set(adapter, cohort, config)
                    clean_sets[attack.evaluation_ids] = (
                        raw,
                        _calibrate_clean(
                            target, cohort, _postprocess_predictions(adapter, cohort, raw), config
                        ),
                    )
                return clean_sets[attack.evaluation_ids]

            threshold_payload["targets"][target] = thresholds
            if config.clean_only:
                summary, categories, images = _clean_only_rows(
                    target, fixed_samples, clean, thresholds, config, cohort_source
                )
                all_summary.extend(summary)
                all_categories.extend(categories)
                all_images.extend(images)
                continue
            if config.evaluate_bidirectional:
                # The two directions of a V2 pair run back to back, so only one
                # condition's raw attacked predictions are ever held.
                target_attacks = sorted(
                    target_attacks, key=lambda item: (_pair_key(item), item.condition_id)
                )
            pending: dict[tuple[str, ...], tuple[Attack, dict[str, Prediction]]] = {}
            for attack in target_attacks:
                raw_attacked: dict[str, Prediction] | None = (
                    {} if config.evaluate_bidirectional else None
                )
                attack_clean, attack_thresholds = cohort_clean(attack)
                summary, categories, images, predictions, delta, delta_index = _evaluate_condition(
                    attack, indexed, attack_clean, adapter, attack_thresholds, config,
                    clean_metrics=clean_metrics, raw_out=raw_attacked,
                    reference_samples=reference,
                )
                all_summary.extend(summary)
                all_categories.extend(categories)
                all_images.extend(images)
                if raw_attacked is not None:
                    partner = pending.pop(_pair_key(attack), None)
                    if partner is None:
                        pending[_pair_key(attack)] = (attack, raw_attacked)
                    else:
                        by_direction = {
                            item.record["direction"]: item for item in (partner[0], attack)
                        }
                        pair_summary, pair_categories = _evaluate_bidirectional(
                            by_direction["normal_to_abnormal"],
                            by_direction["abnormal_to_normal"],
                            {**partner[1], **raw_attacked},
                            indexed, attack_clean, adapter, attack_thresholds, config,
                            clean_metrics, reference_samples=reference,
                        )
                        v2_summary.extend(pair_summary)
                        v2_categories.extend(pair_categories)
                # A second pass over the images this delta was fitted on. Its
                # rows are marked partition=attack_train and kept beside the
                # held-out ones rather than pooled with them; the gap between
                # the two is the generalisation measure. Qualitative samples and
                # saved predictions stay with the held-out pass, which is what
                # the benchmark delivers.
                if config.evaluate_attack_train and attack.train_ids:
                    train_summary, train_categories, train_images, *_ = (
                        _evaluate_condition(
                            attack, indexed, raw_clean, adapter, thresholds,
                            config, clean_metrics=clean_metrics,
                            partition="attack_train", reference_samples=reference,
                        )
                    )
                    all_summary.extend(train_summary)
                    all_categories.extend(train_categories)
                    all_images.extend(train_images)
                if config.save_predictions:
                    prediction_dir = output / "predictions" / attack.record["prompt_mode"] / attack.record["setup_id"]
                    prediction_dir.mkdir(parents=True, exist_ok=True)
                    np.savez_compressed(prediction_dir / f"{attack.condition_id}.npz", **predictions)
                if config.save_qualitative_samples:
                    separated_sample_slice = slice_root(
                        structured_samples_output, attack.record
                    )
                    condition_sample_dirs: list[Path] = []
                    for threshold_mode in config.qualitative_threshold_modes:
                        selected_rows = [
                            row for row in images
                            if row["pixel_threshold_mode"] == threshold_mode
                            and int(row["attacked"])
                        ]
                        sample_arguments = dict(
                            rows=selected_rows,
                            samples_by_id=indexed,
                            sample_ids=predictions["sample_ids"].tolist(),
                            clean_maps=predictions["clean_maps"],
                            adversarial_maps=predictions["adversarial_maps"],
                            delta=delta, delta_index=delta_index,
                            image_size=config.image_size,
                            gaussian_sigma=config.gaussian_sigma,
                        )
                        export_samples(
                            separated_sample_slice / threshold_mode,
                            condition_id=compact_sample_condition_id(attack.record),
                            **sample_arguments,
                        )
                        condition_sample_dirs.append(
                            separated_sample_slice / threshold_mode
                            / compact_sample_condition_id(attack.record)
                        )
                    sample_budget.register(
                        str(attack.record["scope"]),
                        _condition_sample_rank(summary),
                        condition_sample_dirs,
                    )
            # A condition whose other direction was not selected has no V2.
            v2_unpaired.extend(attack.condition_id for attack, _ in pending.values())
        finally:
            adapter.close()
            # This target's rows are already in the lists above; its clean and
            # attacked predictions are not needed again. Without this they stay
            # referenced until the next target overwrites the names, i.e. after
            # that target's own clean pass has been held as well.
            adapter = raw_clean = clean = clean_metrics = clean_sets = None
            cohort_clean = pending = partner = raw_attacked = predictions = None
            attack_clean = delta = delta_index = None
            summary = categories = images = None
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            _MAP_DIR = None
            if map_dir is not None:
                shutil.rmtree(map_dir, ignore_errors=True)

    if not all_summary:
        raise ValueError("No selected conditions had a configured target")
    kept = sample_budget.summary()
    if kept:
        print("Qualitative samples kept per scope:", kept)
    if v2_only:
        # V2 is built from fresh inference while V1 is from the stored run; a
        # changed model, adapter or perturbation would make the two disagree.
        _check_v1_unchanged(output / "summary.csv", all_summary)
    else:
        _write_csv(output / "summary.csv", all_summary)
        _write_csv(output / "category_metrics.csv", all_categories)
        _write_csv(output / "per_image.csv", all_images)
    # V2 sits beside V1, never inside it, so a script averaging summary.csv
    # cannot pool the two by accident.
    if v2_summary:
        _write_csv(output / "summary_v2.csv", v2_summary)
        _write_csv(output / "category_metrics_v2.csv", v2_categories)
    if config.evaluate_bidirectional:
        if v2_unpaired:
            print(f"V2 skipped for {len(v2_unpaired)} condition(s) without their other direction")
        record.update(v2_pair_count=len(v2_summary), v2_unpaired_conditions=v2_unpaired)
    if v2_only:
        record.finish("completed")
        if config.write_separated_results and v2_summary:
            write_separated_v2(structured_output, v2_summary, v2_categories)
        if config.create_output_archives:
            archive_directory(output, exclude_top_level=("extracted_attacks",))
            if config.write_separated_results and structured_output.is_dir():
                archive_directory(structured_output)
        return output
    threshold_payload["resolved_model_settings_by_target"] = resolved_model_settings
    write_json(output / "thresholds.json", threshold_payload, default=_json_value)
    # Checkpoints are named and hashed, never copied: the hash is what pins the
    # weights a number came from without carrying gigabytes alongside it.
    record.update(cohort=provenance_cohort(all_images, manifest_snapshot))
    record.finish("completed")
    config_payload = record.payload
    write_json(output / "manifest_snapshot.json", manifest_snapshot, default=_json_value)
    # The separated tree and the qualitative samples are both filed under the
    # setup and prompt mode of an attack, so a clean-only run has nowhere to put
    # them and produces the consolidated directory alone.
    separated = config.write_separated_results and not config.clean_only
    if separated:
        write_separated_numerical(
            structured_output,
            summary_rows=all_summary,
            category_rows=all_categories,
            image_rows=all_images,
            v2_summary_rows=v2_summary,
            v2_category_rows=v2_categories,
            manifest_records=manifest_snapshot,
            thresholds=threshold_payload,
            config=config,
            run_config=config_payload,
        )
    if config.create_output_archives:
        # Extraction is a disposable input cache, not an evaluation result.
        archive_directory(output, exclude_top_level=("extracted_attacks",))
        if config.save_qualitative_samples and not config.clean_only:
            archive_directory(structured_samples_output)
        if separated:
            archive_directory(structured_output)
    return output
