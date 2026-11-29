# Fixed Perturbation Evaluator

This repository is a fresh, model-extensible black-box evaluation pipeline for
the perturbation datasets produced by the object-agnostic prompt experiments.
It does not generate or optimize attacks. The perturbation manifest and its
fixed protocol CSVs are always authoritative.

The target adapters are AnomalyCLIP, AA-CLIP, AdaCLIP, FAPrompt, Crane,
APRIL-GAN, FB-CLIP, Tipsomaly, VCP-CLIP, FiLo, Bayes-PFL, AF-CLIP, CoPS, MRAD
and two independent WinCLIP ports (`winclip`, `winclip_accurate`), plus Crane+
and AnoVL, and few-shot SubspaceAD, INP-Former, FADE,
InCTRL, UniVAD, DictAS, KAG-Prompt and PromptAD and few-shot variants of
WinCLIP, AF-CLIP and APRIL-GAN. The shared evaluator owns attack
discovery, fixed-cohort validation, RGB construction, metrics, thresholds, and
result files; model-specific loading, preprocessing, prompting, and inference
stay behind a small adapter interface.

## What it accepts

`attacks_root` may point to the complete uploaded Kaggle dataset, one setup
directory, or one ZIP file. ZIP files anywhere below the root are discovered
and safely extracted into the writable evaluation cache. Both layouts below are
supported:

```text
setups/<settings>/<scope>/ep<budget>/{frozen_prompt,learnable_prompt}/

# and the older flat tree, still read:
setups/{frozen_prompt,learnable_prompt}/<setup_id>/
  canonical_clip_per_dataset/
  canonical_clip_cross_dataset/
  canonical_clip_per_category/
  canonical_clip_per_image/
```

`<settings>` is the setup ID minus its leading budget component and the prompt
suffix, so budgets worth comparing sit in one directory listing, and each scope
directory carries only the budget that scope spends. Two consequences follow.
The flat setup ID is no longer a path component, so it is read from the
manifest's own `setup_id`, with the path as the fallback for older bundles. A
bundle filed under the grouped tree whose manifest omits `setup_id` is refused at
discovery rather than labelled `unspecified_setup`: that layout provably cannot
supply the ID, and a silent placeholder pools every setup under one name and only
surfaces later, as an empty selection after a whole run has been paid for. And
`<settings>` and the budget are read from the path rather than derived from the
ID, because the two can disagree: under `halfcross` the cross scope reuses the
per-dataset delta, so its budget is dropped from the ID while the directory
still records it. Both are kept as result columns.

`per_dataset` and `cross_dataset` are dataset-level scopes. `per_dataset` always
trains on the source attack-train partition and evaluates on that dataset's
evaluation partition. Cross-dataset cohort selection is independent of the
balanced/full split protocol: `_halfcross` reuses that perturbation on the other
dataset's evaluation partition, while `_fullcross` trains and evaluates on both
retained partitions of the respective source and target datasets. Setup IDs
follow
`ep{E}[_cross{X}][_cat{C}_img{I}]_eps{E}[_ce_focal_dice|_hinge{H}][_mom{M}][_sga[k{K}][ib{B}]][_linear_step|_cosine_step][_best][_full][_fullcross|_halfcross][_train{P}][_alltargets][_random][_learnable_prompt]`,
mirroring the generator's `compose_setup_id`. The budget and epsilon grids are
swept, so neither is a fixed set, and any number may be fractional with a
decimal point written `p` (`ep7p14`, `eps0p02`, `train12p5`). The generator
budgets each scope in epochs and derives its step count from the training-set
size, so `optimization_epochs` is what the setup fixes and `optimization_steps`
is what the condition cost; both are result columns, and two conditions in one
setup can legitimately differ in steps. The historical `steps{N}` spelling still
parses, so bundles and results produced before that change keep working.
`margin_topk` is the default objective and adds no component, so
`_ce_focal_dice` names the alternate; under the older `steps{N}` spelling that
was the other way round, which is how a manifest missing `loss_formulation` is
still read correctly on either side of the change. `_cat{C}_img{I}` appears only
when the per-category and per-image budgets differ from the per-dataset one, and
`_full` only under the full split protocol, which keeps every test image instead
of downsampling each category to equal labels; the balanced protocol adds no
component. `_fullcross` and `_halfcross` independently record which source and
target partitions cross-dataset transfer uses; because `_full` is a prefix of
`_fullcross` the parser guards the protocol with a lookahead, without which it
swallows the front of the data mode and drops every later component. `_cross{X}`
appears only when cross-dataset takes an epoch budget of its own. The remaining
components each name a setting that changes the perturbation and is absent at
its default: `_hinge{H}` the margin displacement hinge, which only a margin_topk
setup can carry since ce_focal_dice is already bounded; `_mom{M}` the momentum
decay; `_sga` the SGA optimiser, where sign-PGD adds nothing and SGA's defaults
(K = 4 passes, inner batch 2) add nothing beyond `sga`, while any other value
names itself (`_sgak1`, `_sgaib1`, `_sgak1ib1`); `_linear_step` or `_cosine_step`
the step-size schedule, where `constant` adds nothing; `_best` the returned
iterate, where `final` adds nothing; and `_random` the unoptimised random-sign
control delta, which must never share a setup ID with the run it controls for. The
`_train{P}` component appears only when the attack-train fraction is below 1.0,
and it is preserved: a 20% run and a full run are different setups. Every
optional component must be parsed, because an unmatched one truncates the ID
rather than failing, which would silently pool two different setups. The
normalized setup ID drops only `_learnable_prompt`, which is already carried by
the prompt-mode axis. `attack_train_fraction` is also kept as a result column.

and separate scope ZIPs such as
`canonical_clip_per_dataset_<datasets>_<setup_id>.zip`. A bundle must contain:

- `attack_manifest.csv`;
- `evaluation_test_indices.csv` (directly, or in the setup's `protocol/` folder);
- `complete_retained_indices.csv` for `_fullcross` conditions, containing both
  partitions for source datasets and evaluation-only targets;
- the `.pt` perturbations referenced by the manifest.

The reader accepts `noise_file`, `perturbation_file`, `delta_file`, or
`artifact_path`, and accepts scope names with or without the `per_` prefix.
`loss_formulation`, prompt provenance, setup ID, source/target dataset, scope,
direction, and loss mode are preserved as result axes.

Validation is deliberately strict:

- fixed protocol IDs must exist in the mounted target dataset;
- attacked IDs must equal the source-label subset of the fixed cohort;
- direction and source/target labels must agree;
- checksums, tensor shapes, finite values, and the L-infinity budget are checked;
- per-image tensors must carry a unique `sample_ids` list with exact alignment.

## Metrics

All performance metrics use continuous scores and a `0-100` scale:

- image AUROC, average precision, and F1-max;
- pixel AUROC and F1-max;
- AUPRO integrated through FPR 0.30, computed as FasterAUPRO
  (<https://github.com/AlirezaSalehy/FasterAUPRO>) and therefore AnomalyCLIP
  compute it: 200 evenly spaced thresholds, the points below FPR 0.30 rescaled
  to [0, 1]. This reads a few tenths below the official MVTec AD evaluation
  code, which uses every score as a threshold.

For every metric, `delta = clean - adversarial`, so positive values mean
degradation. The evaluator also reports clean/adversarial accuracy, FPR, FNR,
image flip rate, eligible targeted image ASR, directional score/map shifts, and
realized L-infinity distance.

Pixel decisions are reported under three frozen modes from one inference pass:

1. `fixed_0_5`;
2. `image_f1` (the clean category-level image F1 threshold, applied to pixels
   only as an ablation);
3. `clean_pixel_f1` (a separately calibrated clean category-level pixel F1
   threshold).

Target-region success uses the recorded fixed region for normal-to-abnormal and
the ground-truth defect mask for abnormal-to-normal. Normal-to-abnormal also
gets the newer location-free Top-K metric. Only pixels cleanly predicted as the
source class are eligible, and an image succeeds when at least 50% of eligible
pixels flip. Only macro rates are exported: every image counts once, as the
image-level metrics already treat it and as the per-category `__macro__`
aggregation does elsewhere. Pooling pixels instead let one image with a large
defect region speak for the whole cohort. The per-image eligible, flip and
success counts are still written to `category_metrics.csv`: the macro ASR is
computed from the success flags, and the pixel counts are what separates a
cohort where nothing flipped from one where nothing was eligible.

`selected_metrics_only: true` skips the two expensive parts: AUPRO, whose columns
are written as NaN, and the qualitative samples. Everything else above is still
computed, including pixel AUROC and F1-max (both read off one sorted curve) and
the target-region and location-free Top-K flip rates and ASR.

Thresholds are calibrated only from the clean fixed evaluation cohort and then
frozen. Because this uses labeled evaluation data, these are benchmark oracle
operating points, not deployment calibration.

## V2: both directions at once

Each condition above (V1) attacks one class: N->A perturbs the normal images,
A->N the defective ones. `evaluate_bidirectional: true` (the default) also
scores V2, where every image carries the perturbation of its harmful direction
- normals the N->A delta, defects the A->N delta - as one cohort. This is the
worst case the adversarial-robustness literature reports; for a binary detector
it equals an untargeted attack.

V2 runs no extra inference. The two directions of a pair (same setup, scope,
prompt mode, datasets, category, loss) are evaluated back to back, their raw
attacked predictions are merged, postprocessed once against the clean
reference, and scored. A condition whose other direction was not selected gets
no V2; `run_config_<model>.json` lists it under `v2_unpaired_conditions`.

The rows go to `summary_v2.csv` (one per pair) and `category_metrics_v2.csv`,
beside the V1 files in the model folder and in each separated slice, so nothing
that reads `summary.csv` can pool V1 and V2 by accident. They carry the image
and pixel ranking metrics (AUROC, AP, F1-max, pixel AUROC, F1-max, AUPRO),
accuracy / FPR / FNR at the frozen threshold, the flip rate, the untargeted ASR
(correct when clean, wrong now) and each direction's targeted ASR, plus
`n2a_condition_id` / `a2n_condition_id` naming the two V1 conditions. There is
no per-image V2 file: each image's attacked output is the one its own V1
condition already wrote to `per_image.csv` (identical unless an adapter
normalises over the attacked cohort itself).

That holds for every current zero-shot adapter. AA-CLIP, APRIL-GAN, Bayes-PFL
and VCP-CLIP (and the few-shot DictAS) normalise, but only with ranges taken
from the clean reference; Bayes-PFL's top-k mean is per image. AdaCLIP,
AF-CLIP, AnomalyCLIP, AnoVL, COPS, CRANE, CRANE+, FAPrompt, FB-CLIP, FiLo,
MRAD, Tipsomaly, WinCLIP and accurate WinCLIP do not normalise at all. A new
adapter that fits its normalisation on the attacked images would break this
and need a per-image V2 file.

A model folder that already holds V1 results (`summary.csv`) is handled as
follows when `overwrite` is false. The current settings are first compared with
the stored `run_config_<model>.json` on those that change the numbers: model,
targets, the condition filters, `max_conditions`, `clean_only`,
`evaluate_attack_train`, `selected_metrics_only`, image size, Gaussian sigma,
the AUPRO, pixel-threshold, pixel-success and Top-K settings, and the model
kwargs. Paths in the kwargs count by their last two parts only, so the same
checkpoint evaluated from another run folder is no change. Batch size, device,
output paths, archives and qualitative samples never count.

| Settings vs stored | `evaluate_bidirectional` | V2 files | What a new run does |
|---|---|---|---|
| changed | any | any | re-evaluates everything from scratch, listing the changed settings in the log; the stored result is replaced |
| same | false | - | stops with "Results already exist", as before |
| same | true | missing, or not covering every stored pair | adds V2 only |
| same | true | complete | nothing |

So V1 and V2 always come from the same settings: switching AUPRO on for a
model evaluated without it recomputes both rather than adding V2 with AUPRO
beside a V1 without. Every full run (also with `overwrite: true`) first deletes
V2 files left by an earlier run, which no longer belong to the new V1.

Adding V2 to a stored result reruns inference on the held-out half only (the
maps V2 needs were not saved) for exactly the conditions `summary.csv` holds,
with the fitted half, qualitative samples and saved predictions switched off.
The recomputed V1 rows are compared with the stored ones and the run stops if
they disagree beyond float noise, since that means the model, adapter or
perturbations changed and V2 would not match its V1. Only `summary_v2.csv`,
`category_metrics_v2.csv` (also in each separated slice) and
`run_config_v2_<model>.json` are written, plus refreshed archives; every V1 file
is left as it was. `overwrite: true` still reruns everything.

## Scoring the images a perturbation was fitted on

`evaluate_attack_train: true` scores each perturbation a second time, over the
images it was optimised on, and writes those as their own rows marked
`partition=attack_train`; the held-out rows keep `partition=evaluation`. The two
are never pooled - they answer different questions, and the gap between them is
the generalisation measure for a universal delta. One that scores well where it
was fitted and poorly elsewhere memorised its cohort, which reporting only the
held-out number hides.

Thresholds stay calibrated on the held-out cohort and are then frozen, so both
partitions are scored against the same operating points. Recalibrating on the
fitted images would give them their own and make the two incomparable.

It applies where the fitted images are inside the cohort being scored, which is
`per_dataset` and `per_category`. Both fit one shared tensor and hold images
back, so the delta can be applied to the training half after the fact - no
regeneration is needed, since every bundle already ships
`attack_train_indices.csv`.

Two conditions have no fitted cohort to score. `per_image` fits the single image
it attacks and holds nothing back. A condition whose `source_dataset` differs
from its `target_dataset` has the mirror problem: the delta was fitted on the
source, so the target contains none of those images and every target image is
already held out. Both produce held-out rows only. The comparison the second
would give is reported anyway - under `halfcross` the cross delta *is* the
per-dataset delta, so its fitted rows appear on the `per_dataset` condition.

A bundle that ships no `attack_train_indices.csv` is not an error: the held-out
evaluation does not depend on it, so such a bundle simply yields no fitted rows.


### The per-image attack cohort

A per-image bundle records `per_image_attack_cohort`, kept as a result column so
a row states which images it covers. The generator's default, `evaluation`,
attacks the cohort every other scope is scored on, which is what keeps the four
scopes comparable.

`PER_IMAGE_ATTACK_COHORT=all` attacks every retained image, the attack-train
half included. Such a bundle is read from `complete_retained_indices.csv`, the
same complete cohort a `fullcross` bundle uses, so all of it is scored. A delta
that fits the image it attacks leaks nothing by covering more images; `all` is a
different cohort, not a weaker one.

Because it is a different cohort, a row from one is not interchangeable with a
row scored on the evaluation half. Two things keep that visible: `all` names
itself in the setup ID as `_alltargets`, so it can never share a setup ID with
its comparable twin and be pooled into one condition, and every row carries
`per_image_attack_cohort` saying which it was.

Cost is one extra evaluation pass per bundle. Qualitative samples and saved
predictions stay with the held-out pass, which is what the benchmark delivers.

## Clean-only runs

`clean_only: true` scores the cohort and stops. No perturbation is loaded, no
adversarial pass runs, and only `clean_*` columns are written - the attack axes
(`setup_id`, `prompt_mode`, `direction`, `loss_mode`) describe something that
does not exist in such a run, so they are absent rather than filled in. It is
the supported way to measure a model's clean performance; previously that meant
generating a throwaway perturbation purely to satisfy the manifest requirement
and then ignoring every adversarial column it produced.

`attacks_root` is optional here, and which cohort is scored follows from it:

- **omitted (`null`)** - the whole mounted test split, `cohort=full_test_split`.
  This is the split published numbers are computed over, so it is the one to use
  when comparing against a paper.
- **provided** - the protocol's fixed evaluation half, exactly the images an
  attacked run scores, `cohort=protocol_evaluation_split`. Use this to read clean
  numbers that line up with adversarial results from the same bundle.

The two are different images and generally different numbers, so every row
carries a `cohort` column and the two can never be silently pooled. Thresholds
are still calibrated and written to `thresholds.json`. The separated tree and the
qualitative samples are filed under a setup and prompt mode, so a clean-only run
produces the consolidated directory alone. See `configs/clean_only.example.json`.

## Official model defaults

AnomalyCLIP uses the official `ViT-L/14@336px` path, 518-pixel inputs, seed
111, prompt depth/context values 9/12/4, DPAM layer 20, feature levels
6/12/18/24, temperature 0.07, and Gaussian sigma 4. MVTec and VisA use their
corresponding released AnomalyCLIP checkpoints. One official ambiguity is worth
knowing: the repository's `test.sh` (and `train.sh`) pass `--features_list 24`,
while the argparse default, `test_one_example.sh`, the paper and the author's
own reply in issue #33 all give 6/12/18/24. The adapter follows the latter. The
choice touches only the anomaly map - the sum of four layer maps versus layer 24
alone - and never the image score.

AA-CLIP uses the official `ViT-L-14-336` OpenAI checkpoint, 518-pixel inputs,
seed 111, residual weights 0.1/0.1, text/image adaptation depths 3/6, levels
6/12/18/24, and CLI-default `relu=False`. Its industrial 7x7, sigma-1 blur is
performed inside the official similarity-map function, so the shared evaluator
sets `gaussian_sigma=0` for AA-CLIP. Official category-level min/max score
aggregation is fitted on clean predictions and frozen before adversarial
evaluation. For zero-shot evaluation, the MVTec target uses `TrainOnVisA`
weights and the VisA target uses `TrainOnMVTec` weights. The authors publish no
adapters, so the ones trained for this project are mirrored on Kaggle and
resolved automatically - `image_checkpoint` and `text_checkpoint` are optional
and only needed to override the lookup.

AdaCLIP uses the official `ViT-L-14-336` OpenAI backbone, 518-pixel inputs,
seed 111, prompting depth/length 4/5, prompting type `SD`, prompting branch
`VL`, HSF aggregation with 20 clusters, and the feature hierarchy derived from
the model config as `layers//4 * {1,2,3,4}`. Its released weights are published
on the authors' HuggingFace Space (the README links Google Drive, which cannot
be fetched unattended), so the adapter downloads and checksum-verifies them on
first use and caches them afterwards. Evaluation is zero-shot exactly as in the
official `test.sh`: the MVTec target uses the `visa_clinicdb` weights and the
VisA target uses the `mvtec_colondb` weights. AdaCLIP returns full-resolution
maps and its official evaluation applies `gaussian_filter(sigma=4)` to them, so
the shared evaluator keeps `gaussian_sigma=4.0`.

The official HSF module constructs scikit-learn `KMeans` without a
`random_state`. The adapter pins that existing instance to `hsf_seed` (default:
the model `seed`, therefore 111) so image scores do not depend on evaluation
order or prior NumPy RNG use. This changes only KMeans initialization
reproducibility; HSF, its 20 clusters, and the official 0.2 score-fusion weight
remain unchanged.

AdaCLIP requires CUDA: its prompt layers cast the learned context with `.half()`
and the official evaluation runs under `torch.cuda.amp.autocast`. Its official
`test.py` refuses any batch size above one because the text-prompt layer is not
batch-safe, so the adapter forwards a single image at a time whatever
`batch_size` is set to.

FAPrompt uses the official `ViT-L/14@336px` path, 518-pixel inputs, seed 111,
prompt depth/context values 9/12/4, DPAM layer 20, temperature 0.07, and the
hardcoded 5/2 positive/negative context lengths with ten negative prompts. Its
score is `0.5 * (text_probs + map_max_score)` over two similarity passes, the
second conditioned on each image's own top-10 patch tokens, so images are
evaluated one at a time as in the official `test.py`. Its official
`gaussian_filter` uses **sigma 10**, so the shared evaluator sets
`gaussian_sigma=10.0` for FAPrompt. The released weights are published only as a
Google Drive folder, so the adapter fetches them by pinned file ID through
`gdown` and verifies a pinned sha256; the MVTec target uses `train_on_visa` and
the VisA target uses `train_on_mvtecad`.

Crane uses the official `ViT-L/14@336px` path, 518-pixel inputs, seed 111,
prompt depth/context values 9/12/4, `replace_with_EAttn` to layer 20 with
`qq+kk+vv` attention, and score-base pooling at alpha 0.5. This is the base
`Crane` row of the paper's Table 1, which `test.sh` runs with
`--dino_model none --soft_mean True --features_list 6 12 18 24 --epoch 5`; the
`Crane+` row is the separate `craneplus` adapter described below. Crane ships its
released checkpoints inside the repository, so cloning it is the download. The
MVTec target uses `trained_on_visa_crane` and the VisA target uses
`trained_on_mvtec_crane`, exactly as `test.sh` does.

APRIL-GAN uses the settings of the official `test_zero_shot.sh`, not the
argparse defaults, which describe its few-shot `ViT-B-16` run: `ViT-L-14-336`
with OpenAI weights, 518-pixel inputs, seed 10, feature levels 6/12/18/24, and
logit scale 100. Its `test.py` sums the per-layer maps and applies no Gaussian
filter at all, so the shared evaluator sets `gaussian_sigma=0` for APRIL-GAN.
Both released checkpoints ship in-repo under `exps/pretrained`, so cloning it is
the download; the MVTec target uses `visa_pretrained` and the VisA target uses
`mvtec_pretrained`.

FB-CLIP uses the official `ViT-L/14@336px` path, 518-pixel inputs, seed 111,
prompt depth/context values 9/12/4, and the `test.sh` feature layers
1/6/12/18/24, which override the argparse default. It returns patch-resolution
maps that the shared evaluator upsamples and blurs at `gaussian_sigma=4.0`,
matching the official loop. Its released weights are Drive-only, so the adapter
fetches them by pinned file ID and verifies a pinned sha256; the MVTec target
uses `train_on_visa` and the VisA target uses `train_on_mvtec`. The adapter
rejects a checkpoint without `model_trainable_params`, where the official script
only warns and silently keeps randomly initialized tensors.

Tipsomaly follows the official `reproduce.sh`: the TIPS `l14h` backbone,
518-pixel inputs, seed 111, industrial fixed prompts, 8 learnable prompt tokens
with `concat` learning, decoupled prompting, and local-to-global aggregation.
TIPS is trained **without image normalization** (`create_transforms_tips` uses
mean 0 and std 1), so the adapter leaves inputs in `[0, 1]`. Its
`regrid_upsample_smooth` bilinear-upsamples and then applies
`gaussian_filter(sigma=4)`, which the shared evaluator reproduces at
`gaussian_sigma=4.0`. Its `calc_soft_score` **divides** the image-text
similarity by the TIPS temperature before the softmax, and `train.py` optimized
the learnable prompts under that same division, so the adapter divides too. The
official loop reports two image scores, one per TIPS class token;
`cls_token_index` defaults to 1, selecting TIPS's second (spatial) global token,
which the paper uses in its final image-level score. Index 0 remains available
for reproducing the object-centric-token ablation.
Learned prompts ship in-repo under `workspaces/`, so cloning it is the download;
the MVTec target uses `trained_on_visa_default` and the VisA target uses
`trained_on_mvtec_default`.

VCP-CLIP uses the settings of the official `test.sh`, which match its argparse
defaults: `ViT-L-14-336` on the exact OpenAI `ViT-L-14-336px.pt` backbone,
518-pixel inputs, seed 333, feature levels 6/12/18/24, `prompt_len` 2,
`deep_prompt_len` 1, `total_d_layer_len` 11, and `use_global` enabled. Its
`calcuate_metric` blends the two layer-averaged maps at `alpha=0.2`, blurs the
blend at **sigma 8**, and only then min-max normalizes each category's maps and
image scores; because the blur precedes that normalization, the adapter applies
it internally and the shared evaluator sets `gaussian_sigma=0` for VCP-CLIP.
Image scores are the summed means of each unblurred map's top-2000 pixels. The
category-level min/max aggregation is fitted on clean predictions and frozen
before adversarial evaluation, as for AA-CLIP. The backbone is downloaded from
OpenAI and the released weights from Google Drive, both checksum-verified; the
MVTec target uses `train_visa` and the VisA target uses `train_mvtec`.

FiLo uses the official `test.sh` and its argparse defaults: CLIP `ViT-L-14-336`
with OpenAI weights at 518 pixels, feature levels 6/12/18/24, `n_ctx` 12, and a
fine-tuned Grounding DINO (`GroundingDINO_SwinT_OGC`) at box/area thresholds
0.25/0.7. Grounding DINO is captioned with the GPT-written descriptions of the
category, the highest-scoring anomaly box selects one of nine position words for
the position-enhanced prompts, and the final map is damped to 0.7 outside the
proposed boxes. Its `GaussianBlur(3, 4.0)` runs per layer inside the model, so
the shared evaluator sets `gaussian_sigma=0` for FiLo, and the image score is
`(abnormal text logit + map max) / 2` taken before the box damping. All four
weights are pulled from the authors' HuggingFace repository and verified against
its LFS digests; the MVTec target uses `filo_train_on_visa` with
`grounding_train_on_visa` and the VisA target the MVTec-trained pair. The FiLo
head stores the frozen CLIP alongside its trained modules, so each target needs
about 3.3 GB of weights.

Two FiLo details differ from a naive reading of its `test.py`. Its argparse
exposes `--text_threshold`, but `test.py` immediately overwrites it with
`box_threshold`, so only `box_threshold` has any effect and the adapter exposes
only that. And the official loop re-reads each image from disk for Grounding
DINO while feeding CLIP the transformed tensor; the adapter drives both branches
from the evaluated tensor instead, since re-reading the file would bypass the
perturbation entirely. That branch's aspect-preserving resize is a no-op on the
square 518-pixel cohort images, so the only remaining difference is its ImageNet
normalization, which the adapter applies. Grounding DINO also calls a compiled
CUDA extension for deformable attention whenever its tensors are on a GPU and
raises when it was never built, so the adapter falls back to the reference
PyTorch implementation the same module already uses on CPU; `runtime_metadata`
records which path ran. FiLo scores one image at a time whatever `batch_size` is
set to, because Grounding DINO picks a position word per image.

Bayes-PFL uses the settings of the official `test.sh`: `ViT-L-14-336` on the
pinned OpenAI `ViT-L-14-336px.pt` backbone at 518 pixels, features 6/12/18/24, a
prompt bank of 3 prompts with 5 context and 5 state tokens, 10 planar flows and
10 Monte Carlo samples, and seed 333. That gives 30 prompt draws per image.
`calcuate_metric_pixel` blurs the maps at sigma 8 and does **not** normalize
them, so the shared evaluator keeps `gaussian_sigma=8.0`. The image score fuses
two per-category min-max normalized parts at 0.5/0.5: the Monte Carlo averaged
text probability, and the mean of the unblurred map's top-k pixels, where k is 20
for the fine-grained VisA categories (`capsules`, `cashew`, `chewinggum`,
`macaroni1`, `macaroni2`, `pipe_fryum`, `screw`) and 2000 otherwise. That
normalization is fitted on the clean cohort and frozen for the adversarial pass.
The MVTec target uses `train_visa` and the VisA target uses `train_mvtec`; both
are Drive-hosted and checksum-verified.

Two properties of Bayes-PFL need care under a matched clean-versus-adversarial
protocol. Its prompt sampling is **stochastic**, so the adapter resets the RNG to
the seed before each image; a given image then draws the same 30 prompts on both
passes, where the official loop lets the RNG advance across the test set and
would make the two passes incomparable. And `forward_ensemble` caches the
image-agnostic state latents from the first test image it ever sees and reuses
them for the rest of the run; that cache is deliberately left alone, so the
latents are fitted on clean data and frozen for the adversarial pass. Its
image-score softmax is also taken over the flattened batch, which is only correct
for a batch of one, so the adapter scores one image at a time whatever
`batch_size` is set to.

AF-CLIP uses the zero-shot rows of the official `test.sh` and its argparse
defaults: CLIP `ViT-L/14@336px` at 518 pixels, feature layers 6/12/18/24 each
aggregated over 1x1, 3x3 and 5x5 Gaussian neighbourhoods, a 12-token learned
state prompt in front of the fixed `without defect.` / `with defect.` pair, the
trained adaptor on the patch tokens, and seed 122. The zero-shot branch leaves
`memorybank` unset, so `detect_forward` reduces to `detect_forward_seg` and the
`alpha` flag never applies; the adapter refuses to run if the memory bank is
somehow populated. Scores and maps are used raw — the official loop performs no
normalization anywhere — and its bilinear upsample plus `gaussian_filter(sigma=4)`
is exactly what the shared evaluator does, so `gaussian_sigma=4.0`. The weights
are committed to the repository as `<source>_prompt.pt` and `<source>_adaptor.pt`
named after the dataset they were trained on, so cloning it is the download; the
MVTec target uses the VisA-trained pair and the VisA target the MVTec-trained
one. They are pickled tensors and modules rather than state dicts, so the adapter
loads them with `weights_only=False`.

**Crane+** is the second row of the same Crane table, which test.sh runs as
`--epoch 5 --dino_model dinov2 --features_list 24`. It differs from the base
Crane row in three ways, two of them easy to miss: it adds the D-Attention branch
(a `dinov2_vitb14_reg` backbone pulled from torch.hub, which sees the same
perturbed pixels through an un-normalize/re-normalize step), it reads **one**
feature level instead of four, and it leaves `--soft_mean` at its argparse
default of **False** - the base row passes `--soft_mean True` explicitly, so the
per-layer maps are averaged as logits and the softmax is taken once at the end.
Its weights ship in the repository as `trained_on_*_cranep/epoch_5.pth`.

**AnoVL** follows `test_zero_shot.sh`: a `ViT-B-16-plus-240` backbone with
`laion400m_e32` weights at 240 pixels, token layers 3/6/9/12, the architecture
surgery that swaps the last blocks for v-v attention, and `--adapter True
--epoch 5`. It is training-free: there is no released checkpoint, and its
projection `LinearLayer` turns out to apply CLIP's own `ln_post @ proj` rather
than a learned head.

Its unusual property is a **per-image test-time adaptation**. For each image the
class's adapter weights are re-initialized and trained for five AdamW steps at
1e-3 on an entropy objective computed from that image alone. Matching the
upstream scripts, the category optimizer (including its moment state) is retained
while the Linear/Conv weights are reset. The evaluator reseeds before each image
so the same image receives matching stochastic adaptation on clean and attacked
passes. `test_zero_shot.sh` runs MVTec through `vl_test.py` with the 22-view
`aug`, while VisA runs through `vis_test.py`, which uses two overlapping square
tiles and blends their maps back together. The scripts also select different
adapter modules (`TextAdapter` vs `Adapter`) and seeds (111 vs 42). One indexing
note: the transformer appends **two** tensors per
requested layer - the v-v branch and the original - so four layers give eight
entries and the scripts' `if layer != 6: continue` selects the v-v branch of
layer 12. At four entries it reads like a dead loop, which it is not.

CoPS uses the settings of the official `shell/test.sh`: CLIP `ViT-L/14@336px` at
518 pixels with DPAM at layer 24, prompt depth/context 8/12/4, a 6-vector
prototype bank, feature layer 24 only, and seed 0. Its weights are committed to
the repository, so cloning it is the download; the MVTec target uses the
VisA-trained `epoch_10` and the VisA target the MVTec-trained `epoch_5`. Its
`gaussian_filter(sigma=4)` runs on the upsampled map, which the shared evaluator
reproduces at `gaussian_sigma=4.0`.

Three CoPS details are easy to get wrong. `get_fullsize_map` is called without
its `mode` argument, so it falls through to the training branch and the map is
upsampled with **nearest** interpolation rather than bilinear. The `alpha`/`beta`
fusion weights (0.35/1.0 versus 0.26/0.9) and the neighbourhood kernel (3 versus
5) branch on whether "visa" appears in the **test** dataset name, not the
trained one. And the prototype distances are min-max normalized over the whole
batch tensor, which only matches the official `batch_size 1` when images are
scored individually, so the adapter scores one at a time. Its ICTS branch also
samples 10 latents per image, so the RNG is reset to the seed before each image,
exactly as for Bayes-PFL.

MRAD uses the README quick start and the `test.py` defaults: CLIP
`ViT-L/14@336px` at 518 pixels with DPAM at layer 24, prompt depth/context
9/12/4, the `mrad-clip` variant, sigma 4, and fusion weight `k=0.7`. The image
score combines the CLIP-side probability with the mean of the top 1 percent of
map pixels, and because that top-k is taken on the blurred map the blur runs
inside the adapter and the evaluator keeps `gaussian_sigma=0`. `feature_map_layer`
defaults to `[0, 1, 2, 3]` and the loop keeps only indices at or above its last
element, so exactly one projection layer contributes. Six Drive files are needed
per run - one checkpoint per target plus the image and patch memory banks for
each source dataset - and all are checksum-verified.

MRAD's memory banks deserve a note, because a retrieval model is exactly the
shape of method that breaks a matched protocol. They do not: `test.py` loads
them with `load_cache=True` before the test loop and nothing writes to them while
images are scored, so a prediction never depends on which images preceded it.
The banks are built from the dataset that is not being evaluated, which is what
makes the protocol zero-shot.

`winclip` follows **caoyunkang/WinClip** and uses `eval_WinCLIP.py` at its
defaults: the `ViT-B-16-plus-240` backbone
with `laion400m_e32` weights, 240-pixel inputs, window scales (2, 3), a
400-pixel output grid, and seed 111. It is **training-free**, so there is no
checkpoint at all beyond the backbone, which open_clip downloads on first use.
The image score is the maximum of the map, exactly as `metric_cal` computes it,
and the official Gaussian filter is commented out, so `gaussian_sigma=0`.

Two WinCLIP properties are reproduced deliberately rather than simplified. With
`k_shot` at zero the visual gallery stays empty, so the `textual_visual` fusion
evaluates `1 / (1/t + 1/t)`, i.e. **half** the textual map; that halving is
monotonic and cannot move AUROC, but the frozen thresholds are calibrated on
absolute values, so it matters here. And WinCLIP is a 240-pixel model while the
cohort arrives at 518 pixels, the grid the perturbations are defined on: the
adapter performs the official bicubic resize down to 240 itself, which means the
L-infinity budget applies at 518 and is attenuated by that downsample. That is a
property of evaluating a 240-pixel model against a 518-pixel perturbation, and
`runtime_metadata` records both sizes.

`winclip_accurate` is a **second, independent WinCLIP port**, following
**zqhang/Accurate-WinCLIP-pytorch** and its `reproduce_WinCLIP.py` with the
arguments `zero_shot.sh` passes. WinCLIP publishes no code, so the two ports are
two readings of one paper rather than two spellings of one model, and they are
carried as separate target rows:

| | `winclip` (caoyunkang) | `winclip_accurate` (zqhang) |
|---|---|---|
| prompts | 22 templates, no trailing period, 154 normal / 88 abnormal | 21 templates with trailing periods, one duplicated, 147 / 84 |
| weights | `laion400m_e32` | `laion400m_e31`, hardcoded in `CLIP_AD` and unreachable from `--pretrained` |
| windows | scales (2, 3) on a 400-pixel grid | 48- and 32-pixel kernels on the 16-pixel patch grid |
| image score | maximum of the anomaly map | abnormal softmax probability of the class token |
| map | textual/visual harmonic fusion | harmonic mean of both window scales and the image score |

The image score is the difference that matters. Taking the map maximum ties the
image decision to the segmentation, while the class-token probability is a
separate head, so the two can disagree about an image while agreeing about where
the defect is. Both are training-free, neither blurs its map, and both resize the
518-pixel cohort to 240 themselves, so the L-infinity note above applies equally.

`winclip_accurate` vendors its own `open_clip` under `src/`, which the adapter
puts ahead of any installed copy; its extra therefore deliberately omits
`open_clip_torch`, which could only shadow the vendored one.

`winclip_accurate_fewshot` is the same port with the few-shot memory of
`few_shot.sh` (`reproduce_WinCLIP.py --k_shot 1|2|4`, seed 10). Per class it keeps
the k references' large-window, mid-window and patch tokens; each test token's
few-shot score is half the cosine distance to its nearest memory token, the window
scores are harmonically aggregated onto the patch grid and the three averaged.
That map is **added** to the zero-shot map, and the image score becomes the mean
of the class-token probability and the few-shot map's maximum. It uses the same
pip extra, `winclip_accurate`.

## Few-shot adapters

Four adapters have few-shot counterparts: `winclip_fewshot`,
`winclip_accurate_fewshot`, `afclip_fewshot` and `aprilgan_fewshot`. Each scores the cohort against a small set of normal
**training** images. That reference set is built once per category and never
touched while the cohort is scored, so unlike a transductive method it never
makes one prediction depend on which cohort images came before it. The
references are always the clean originals, loaded through the same `load_image`
the evaluator uses for the cohort: perturbing them would change what "normal"
means between the two passes. Both roots therefore have to be repeated inside
`model_kwargs_by_target` so the adapter can find them.

The three official selection protocols differ, and each is reproduced rather
than unified:

- **WinCLIP** commits its selection to the repository under
  `datasets/seeds_mvtec/<category>/selected_samples_per_run.txt`, which pins the
  exact file stems per run and shot count, so the MVTec runs reproduce the
  paper's exactly. `k_shot` must be 1, 5 or 10 and `experiment_indx` 0, 1 or 2.
  VisA ships no such file — the official loader draws `random.sample` under the
  run seed (111/333/999) — so the adapter draws deterministically from the
  sorted normal training images with that seed.
- **Accurate-WinCLIP** (`dataset.py`) draws `torch.randint` per class, **with
  replacement**, from one generator, classes in `obj_list` order, seed 10. The
  adapter does the same over the sorted normal training images; the exact files
  can differ from upstream, whose indices address `meta.json`'s list and whose
  global generator model construction has already advanced. The files used are
  recorded in `runtime_metadata`.
- **AF-CLIP** uses `np.random.choice` without replacement under the process
  seed, and its few-shot script passes `--seed -1`, a fresh random seed per
  repeat with five repeats averaged. There is no canonical selection, so
  `shot_seed` pins it.
- **APRIL-GAN** uses `torch.randint` under `--seed 42`, which samples **with
  replacement**, so a shot may legitimately repeat. The draw is kept, but the
  exact official selection cannot be reproduced from outside: its indices
  address an `os.listdir`-ordered file list and advance one global RNG across
  categories, so the adapter seeds a fresh draw per category over the sorted
  training images.

### IQE-CLIP and MadCLIP: abnormal shots from the test split

IQE-CLIP (`iqeclip`, `iqeclip_fewshot`) and MadCLIP (`madclip_fewshot`) are medical
repositories with no MVTec AD / VisA support and no usable weights;
`train_pipeline/train_iqeclip.sh` and `train_madclip.sh` train them with the official
scripts at their defaults (240 px). Their few-shot setting trains on k **normal and k
abnormal** images with masks, unlike every other few-shot adapter here (normal
references only). The 4 abnormal shots per category are drawn from the test defects,
so the adapters report them through `excluded_images()` and the engine drops them from
the target's samples and from every condition before scoring (recorded as
`excluded_test_ids`). The repos' min-max over the test set is fitted on the clean
predictions (per dataset for zero-shot, per category for few-shot), the checkpoint is
the one the official rule keeps (best test AUC + pAUC; `checkpoint="last"` for the
last epoch), and the `_518` variants run the same checkpoints at 518 px. Two upstream
issues are handled without changing the model: IQE-CLIP's `IQE_CLIP` passes
`Linear1(..., in_channel=1)`, which the published `Linear1` does not accept, and its
`iqm.py` needs `transformers<4.56`. `tests/test_iqe_madclip.py` compares all six
adapters with the official test functions on the same model and images.

### Which shot counts each few-shot model can run

Ten of the fourteen few-shot adapters cover the usual 1/2/4 sweep. Four do not:
two because of what the authors released, two because their weights were
trained for this project at k = 4 only:

| adapter | shot counts | why |
| --- | --- | --- |
| WinCLIP few-shot | **1, 5, 10** | `datasets/*.py` assert `k_shot in [0, 1, 5, 10]`, and the committed `selected_samples_per_run.txt` lists only those selections |
| InCTRL | **2, 4, 8** | the released archives hold `checkpoints/{2,4,8}` and `<dataset>/{2,4,8}/<class>.pt` |
| Accurate-WinCLIP few-shot, AF-CLIP, APRIL-GAN, SubspaceAD, INP-Former, FADE, UniVAD, DictAS, KAG-Prompt, PromptAD | 1, 2, 4 | released weights, pinned selections or a free memory bank at each count |
| ReMP-AD | **4** | no released weights; trained here with the official `train.py`/configs, and the reference set is the one the official `test.py` recorded in `k_shot.txt` at k = 4 (Kaggle `parsagholami1383/rempad-few-shot-checkpoints-mvtec-ad-and-visa`) |
| IIPAD (One-for-All) | **4** | no released weights; the soft prompt is trained per k, here with the official `main.py` at k = 4 (Kaggle `parsagholami1383/iipad-4-shot-checkpoints-mvtec-ad-and-visa`; `checkpoint` `best` = the epoch the paper reports, `last` = final epoch). Runs the soft prompt in eval mode, where upstream leaves dropout on at test time |

So **no single k covers everything**: at k=1 InCTRL drops out, at k=2 or 4
WinCLIP does, and ReMP-AD and IIPAD run at k=4 only. A 1/2/4 table still holds both, just not at every column.

The shipped configs and notebooks each sit at their own model's paper default,
which is a mix of 1, 2 and 4 - deliberately, so a single run reproduces that
model's published setting. **They are therefore not matched to each other**: set
`K_SHOT` (or `SHOT` for INP-Former and InCTRL) explicitly when the point is a
comparison across models rather than a reproduction. Every adapter records the
count it used in `runtime_metadata`, so results stay attributable either way,
and `tests/test_few_shot_counts.py` pins the table above.

Whichever protocol applies, the drawn file names land in `runtime_metadata`
under `reference_images`, so a result always records the exact reference set.

Two further few-shot adapters are not variants of a zero-shot one:

**SubspaceAD** follows `scripts/benchmark_few_shot.sh`: a frozen
`dinov2-with-registers-giant` at **672 pixels**, hidden layers -12 to -18
averaged, PCA keeping 0.99 explained variance, reconstruction-residual scoring
and the `mtop1p` image score. It is training-free, so the only download is the
HuggingFace backbone. The subspace is fitted per category on k normal images
plus 30 rotation augmentations each, disabled for `transistor` as main.py does,
and `post_process_map` blurs at sigma 4 with a 3x3 kernel internally so
`gaussian_sigma` stays 0. Its k-shot draw is a `random.shuffle` under `--seed 42`
over the repository's own file ordering, which cannot be reproduced from outside;
the adapter shuffles the sorted normal training images under that seed instead.
Critically, the reference images are pushed through the **same** 518-then-672
path as the cohort, so the fitted subspace and the scored features come from one
distribution rather than two.

**INP-Former** follows `INP_Former_Few_Shot.py`: the `dinov2reg_vit_base_14`
encoder, a 448-pixel resize with a **392-pixel centre crop**, 6 intrinsic normal
prototypes, target layers 2-9 fused as two groups of four, and the
`evaluation_batch` path at `max_ratio=0.01` and `resize_mask=256`. Its
`get_gaussian_kernel(5, 4)` blur runs inside that path, so `gaussian_sigma` is 0.

INP-Former is the one few-shot adapter that needs **no runtime reference set**:
its released weights were trained on k normal images per category of the target
dataset, so the shots are baked into the checkpoint and `shot` selects which of
the six released files (two datasets x 1/2/4 shots, 620.50 MB each, all
checksum-pinned) to fetch. That also means there is no cross-dataset variant. Note that its centre crop discards
the outer border of the 518-pixel cohort image, so a perturbation placed there
never reaches the model - `runtime_metadata` records both sizes.

**FADE** follows `scripts/run_fade.py` at its defaults, the same settings its
`--experiment-name` spells out (`cm_both_sm_both/img_size_448/1shot`): a
GEM-wrapped `ViT-B/16-plus-240` with `laion400m_e31` weights, language **and**
vision guidance for both classification and segmentation, CLIP features for
language classification at 240 pixels, GEM features for everything else, and
segmentation run at 240, 448 and 896 pixels then averaged onto the 56x56 grid of
the largest. The image score is the mean of the language score and the maximum
of the vision map taken **before** fusion, so it is not recoverable from the
returned map and is computed alongside it; the map is
`0.15 * language + 0.85 * vision`, the vision half first multiplied by 3.5. It is
training-free, so the only download is the open_clip checkpoint and the k-shot
reference is a 1-NN patch memory bank scored by `0.5 * (1 - cosine)`. Two
details are reproduced rather than tidied: the script clips the fused map,
quantizes it to `uint8` and only then resizes it to 448, so the published numbers
come from a 256-level map, and GEM's `encode_text` wraps every prompt once more
in "a photo of a", which the adapter keeps because it is what produced those
numbers. `--normalize-segmentations` is off by default, so no cohort statistic
enters a prediction. The 896-pixel pass is 3137 tokens, so the adapter scores one
image at a time exactly as the official `batch_size=1` loop does, and it is
noticeably slower than the other few-shot adapters.

**InCTRL** follows `test.py` and `engine_test.py`: the `ViT-B-16-plus-240`
configuration wrapped in the repository's `InCTRL` module, 240-pixel inputs,
patch tokens from layers 7, 9 and 11, and the released `checkpoint.pyth` for the
chosen shot count. It is a **generalist** detector - trained on one dataset and
applied to the others - so the model that scores MVTec is the one trained on
VisA and vice versa; `train_dataset` defaults to that pairing and is recorded.
Both the 2.32 GB model archive and the roughly 30 MB sample-prompt archive are
pinned by Drive file id and sha256, and the k normal prompts are the
repository's own published `<category>.pt` tensors, so the shot selection is the
paper's exactly rather than a re-drawn sample. Shots are 2, 4 and 8.

**InCTRL publishes no pixel-level results.** `engine_test.py` reports only
`roc_auc_score` and `average_precision_score` over image scores, and `forward`
returns two image-level numbers. It does compute a per-patch residual internally
- `patch_ref_map`, the mean over the three layers of `0.5 * (1 - cosine)` to the
nearest normal patch - and half the final image score is precisely that map's
maximum. The adapter exposes that 15x15 map as the localization output,
recovering it exactly by wrapping `diff_head`'s `forward` rather than editing the
official code - a `register_forward_hook` would not do, because the official code
calls `self.diff_head.forward(...)` directly and hooks only fire through
`Module.__call__`. It is the model's own map and it is tied to the model's own
score, but it is not a published result: **InCTRL's pixel AUROC, pixel F1 and
AUPRO here have no paper number to be compared against, while its image-level
metrics do.** `runtime_metadata` records this as `map_is_published_result:
false`. One more reproduction note: the official forward reshapes patch features
with `reshape(b, 3, 225, -1)` from a layer-major tensor, which only lines up when
`b == 1`, so the adapter scores one image at a time as AdaCLIP and VCP-CLIP do
for the same reason.

**UniVAD** follows `test.sh` at its defaults - `--image_size 448 --k_shot 1
--round 0` - and UniVAD.py's own fixed settings: CLIP `ViT-L-14-336` with OpenAI
weights at layers 6/12/18/24, DINOv2-giant, DINO ViT-S/8 for the clustering
heatmaps, Grounding DINO SwinT-OGC and SAM-HQ ViT-H for component segmentation,
and the per-category thresholds in `configs/class_histogram/<category>.yaml`. It
is training-free - every weight is a public backbone - and `round` picks the k
normal images by position in the sorted training split, exactly as
`range(round, round + k_shot)` does. The gate it selects from the reference masks
(TEXTURE, SINGLE or MULTI) decides which branches run and is recorded per
category in `runtime_metadata`. `test_univad.py` builds a `GaussianBlur(3, 4.0)`
and never applies it, so `gaussian_sigma` stays at the evaluator's default.

Three things separate it from every other adapter here.

**Cost.** `segment_components.py` precomputes the component masks offline and
`forward` looks them up by file path. Reusing those would mean the mask always
came from the *clean* image, so the attack could never reach Contextual Component
Clustering - one of the three parts of the method - and UniVAD would look robust
for a reason that is an artifact of the harness rather than a property of the
model. The adapter therefore runs Grounding DINO and SAM-HQ on the image actually
being scored. That is the right thing to measure and it is expensive: a SAM-HQ
ViT-H encode plus a Grounding DINO pass per image, on top of the three to five
backbones `forward` already runs. It has not been timed on this project's
hardware, but it is the slowest adapter here by a wide margin - time a small
`max_conditions` run before committing to a sweep.

**Resolution.** The official masks are segmented from the original-resolution
file. The perturbation is only defined on the evaluation grid, so these are
segmented at 448; `runtime_metadata` records both under
`segmentation_resolution`.

**Determinism.** The MULTI gate's setup fits `KMeans(init="k-means++")` with no
`random_state` inside a `while` loop, so the reference side would otherwise
differ run to run. The adapter seeds each successive attempt from `kmeans_seed`,
which keeps a rerun reproducible while still letting the loop advance - the same
fix AdaCLIP's HSF clustering needed.

The official code addresses everything relatively and round-trips masks through
`./masks` and `./heat_masks` for every image, so the adapter runs with the
repository as its working directory and materializes the reference images under
`<repository>/data`, where `setup` reopens them for the MULTI gate. The UniVAD
checkout is therefore **writable state**, not a read-only dependency, and it
needs `--recurse-submodules` plus `pip install -e .` inside
`models/GroundingDINO`.

**DictAS** follows test.sh and the argparse defaults: the repository's own CLIP
on the pinned OpenAI `ViT-L-14-336px.pt` at **336 pixels**, the released
`train_visa.pth` / `train_mvtec.pth` dictionary, and `TEST_For_BESTSEGMENTATION`
left at its default `True`. That default decides three things through
`BESTSEGMENTATION`: the feature levels are **6/12 on MVTec** but 6/12/18/24 on
VisA, `scale_list` stays (1, 3), and the map blur is sigma 6. The blur runs
before both the pixel metrics and the map maximum that feeds the image score, so
the adapter applies it and `gaussian_sigma` is 0. The score is
`0.2 * text probability + 0.8 * map maximum`, each min-max normalized per
category over the cohort - `calcuate_metric_pixel` forces that 0.2 for MVTec and
VisA whatever `--alpha` says - and both normalizations are fitted on clean data
and frozen.

Its k-shot selection is **the published one**, which makes it unusual here. The
repository pins the selection in `fix_few_path`, but as paths into the authors'
own converted `mvisa` tree (`mvtec_000091.bmp` and so on), whose file names do
not exist in the original MVTec/VisA downloads. The repository also ships
`meta_mvtec.json` and `meta_visa.json`, which list every converted name in
per-class order, so each pinned file resolves to a position in the sorted normal
training split; those positions are what the adapter stores, and the test suite
re-derives them from the repository rather than trusting the table. One category
is special: `screw` at k <= 4 has its support set rotated through nine angles,
which is reproduced (on the 518-pixel cohort tensor, since that is the grid the
perturbation lives on).

**KAG-Prompt** follows `code/test_mvtec.py` and `code/test_visa.py`: an
**ImageBind-huge** visual encoder with the released `train_on_*.pt` heads (a
linear decoder, an adapter, the kernel-aware graph module and MMCI), 224-pixel
inputs, feature levels 6/12/18/24 and the fusion weight `r = 0.1`. Despite the
`OpenLLAMAPEFTModel` class name inherited from AnomalyGPT, **no language model is
loaded** - the constructor builds ImageBind and the small heads and nothing else.
The image score is `0.1 * cls_logit + 0.9 * mean(top-30 map pixels)`, taken per
image, so no cohort statistic enters a prediction.

Two properties needed care. The official model loads its images **from disk by
path** inside `extract_multimodal_feature`; handing it file paths here would
bypass the perturbation entirely, so the adapter serves the evaluated tensors
through the repository's own `load_and_transform_vision_data` entry point, keyed
by a sentinel path, leaving the official code unmodified. And its reference
branch contains `if 'mvtec' in 'normal_img_paths'` - a comparison against the
*literal string*, which is always false - so the rotation-augmented path is dead
for every dataset; that is reproduced rather than corrected and recorded as
`rotation_augmented_references: false`. The selection is positional and
reproducible: MVTec asks for files `round + i` and falls back to the last k when
they do not exist (only `toothbrush`, whose train split has 60 images), while
VisA takes a contiguous window at `round * 4`. The ImageBind backbone is a
4.80 GB Drive download, checksum-pinned like the rest.

**PromptAD** follows train_cls.py / train_seg.py and their test counterparts at
the argparse defaults: a `ViT-B-16-plus-240` backbone with `laion400m_e32`
weights at **240 pixels** in fp16, 4 normal context tokens, 1 anomaly context
token, 4 learnable anomaly suffixes, and a 400-pixel output grid. Its
`model(data, 'seg')` blurs at sigma 4 internally, so `gaussian_sigma` is 0.

**The image score and the anomaly map come from different checkpoints**, and
that is the official protocol rather than a shortcut: `test_cls.py` loads a CLS
checkpoint and reports image metrics, `test_seg.py` loads a SEG checkpoint and
reports pixel metrics. The adapter runs both per category, so each half
reproduces the number the paper reports for it, at the cost of two backbone
passes per image.

A checkpoint holds only three tensors - `feature_gallery1`, `feature_gallery2`
and `text_features` - the k-shot memory bank and the learned text anchors. The
prompt learner that produced them is not saved and inference never reads it,
which is why the official test scripts load with `strict=False`. The reference
images are therefore **baked into the checkpoint**, as with INP-Former, and none
are drawn at runtime; the gallery is sized `k_shot * 15 * 15`, so a checkpoint
only loads at the shot count it was trained for.

Two caveats belong with any PromptAD number. The authors publish **no weights** -
PromptAD trains prompts per class, per shot and per task - so these are
checkpoints retrained for this project at seed 111 for 100 epochs, mirrored as a
public Kaggle dataset. And the upstream training script selects the checkpoint on
**best test AUROC over 100 epochs**, an oracle rule that inflates absolute
numbers relative to methods selecting on validation or taking the final epoch;
it is recorded as `checkpoint_selection_rule` so a comparison can account for it.

Two of the three change more than the map. AF-CLIP's `detect_forward` stops
being the zero-shot branch and returns `memory + alpha * segmentation` for both
the map and the image score, which is where its otherwise-dead `alpha` of 0.1
applies. APRIL-GAN overrides `few_shot_features` to 6/12/18/24 where the
argparse default is the few-shot ViT-B 3/6/9, adds a retrieval map to the
zero-shot map, and changes the image score to
`0.5 * (text probability + per-category min-max normalized map maximum)`; that
normalization is fitted on the clean cohort and frozen for the adversarial pass.
WinCLIP's gallery, meanwhile, turns the `textual_visual` fusion into the real
harmonic mean instead of the halved textual map the zero-shot path reduces to.

`build_image_feature_gallery` and `store_memory` both reset their state on every
call, so the official loops only work because their training batch holds every
shot at once; both adapters build each category's reference in a single call for
the same reason.

Batch size is an execution-only setting and may be reduced for Kaggle without
changing model outputs.

## Install and run

```bash
python -m pip install -e ".[anomalyclip]"
cp configs/anomalyclip.example.json anomalyclip.json
# edit the paths
fpeval --config anomalyclip.json
```

The AnomalyCLIP extra includes `thop`, which the official repository imports
while loading its model implementation.

For AA-CLIP, install with `python -m pip install -e ".[aaclip]"`, start from
`configs/aaclip.example.json`, and run the same command. For AdaCLIP, install with
`python -m pip install -e ".[adaclip]"` and start from
`configs/adaclip.example.json`; its `checkpoint` accepts either a local path or
one of the released names `visa_clinicdb`, `mvtec_colondb`, or `all`, and a
name is downloaded into `download_root` and verified against a pinned sha256.
Every other adapter follows the same shape: install `".[<model>]"` and start
from the matching `configs/<model>.example.json`. The FAPrompt, FB-CLIP,
VCP-CLIP, Bayes-PFL, and MRAD extras pull `gdown` because those weights are
Drive-only; if Drive rate-limits a download, fetch the files by hand and pass
their paths. FiLo takes its weights from HuggingFace instead, and its extra
carries Grounding DINO's own dependencies. AF-CLIP and CoPS need no download
beyond the OpenAI backbone, since their weights are committed to their
repositories, and WinCLIP and FADE need no checkpoint at all - FADE's extra
pulls `gem-torch`, which wraps open_clip. InCTRL's extra pulls `gdown` for its
two Drive archives and `iopath`, which its vendored `open_clip/utils/env.py`
builds a PathManager from. UniVAD's extra is the heaviest: it carries Grounding
DINO's dependencies and `pydensecrf`, which builds from a git source, and its two
segmentation checkpoints (662 MB and 2.40 GB) are downloaded into the
repository's `pretrained_ckpts/` and checksum-verified by
`fpeval.adapters.univad.fetch_pretrained`. Crane+ reuses Crane's committed
weights and needs no download beyond the torch.hub DINOv2; AnoVL needs no
checkpoint at all; DictAS pulls `gdown` for its two Drive files and
`albumentations` for the `screw` rotations; and KAG-Prompt pulls `gdown` for its
heads plus the 4.8 GB ImageBind backbone, along with ImageBind's own
`pytorchvideo`, `torchaudio` and `iopath`.

Two adapters take their weights from Kaggle rather than Drive or HuggingFace, and
both fetch them without any manual step. AA-CLIP publishes no adapters, and
PromptAD publishes no prompts at all, so the checkpoints trained for this project
are mirrored as public Kaggle datasets and resolved by
`fpeval.kaggle.download_kaggle_dataset`. A dataset already attached to a Kaggle
session is used in place; otherwise `kagglehub` downloads it, which off Kaggle
needs `~/.kaggle/kaggle.json` or `KAGGLE_USERNAME` / `KAGGLE_KEY`. Passing an
explicit checkpoint path still overrides the lookup entirely.

Neither lookup assumes a fixed path. AA-CLIP's package is
`AA-CLIP_Checkpoints/TrainOn{MVTec,VisA}/{image,text}_adapter.pth`, and
PromptAD's wraps each of its six dataset-and-shot configurations in its own
directory around PromptAD's own `result/` tree. Both resolvers therefore search
for the file and narrow by the training name or by dataset and shot count, so
they keep working whether the inner tree survived packaging or was flattened;
the tests build both shapes. These extras install model runtime libraries without
replacing the environment's PyTorch with an old repository pin. The AA-CLIP extra also includes `ipdb` and `regex`, which
the official repository imports from `model/`, `forward_utils.py`, and its
tokenizer but omits from its own `requirements.txt`.

For local/server runs, each adapter expects an existing checkout of its official
repository and released checkpoints. Target-specific paths are configured under
`model_kwargs_by_target`.

For Kaggle, use the `notebooks/zero_shot/kaggle_<model>.ipynb` matching the
adapter
(`anomalyclip`, `aaclip`, `adaclip`, `faprompt`, `crane`, `aprilgan`, `fbclip`,
`tipsomaly`, `vcpclip`, `filo`, `bayespfl`, `afclip`, `cops`, `mrad`, or
`winclip`), enable GPU and Internet, and attach only:

Notebooks and run scripts are split by regime: `notebooks/zero_shot/` and
`scripts/zero_shot/` hold everything above, and `notebooks/few_shot/` and
`scripts/few_shot/` hold `winclip_fewshot`, `winclip_accurate_fewshot`, `afclip_fewshot`,
`aprilgan_fewshot`, `subspacead` and `inpformer`.

- MVTec AD;
- VisA;
- the generated perturbation dataset containing `setups/`.

The notebooks clone this evaluator and the selected official model repository
into `/kaggle/working` automatically. They discover dataset mounts by structure,
so Kaggle slug/capitalization differences such as
`MVTec-AD/mvtec_anomaly_detection`, `VisA-AD/VisA_20220922`, and
`perturbation-generated/setups` do not require path edits. The AA-CLIP notebook
also downloads its public adapter-checkpoint dataset when it is not attached and
downloads/checksum-verifies the exact OpenAI ViT-L/14@336px base model. The
AdaCLIP notebook downloads and checksum-verifies the released AdaCLIP weights.

The first notebook cell sets `MVTEC_INPUT`, `VISA_INPUT`, and
`PERTURBATION_INPUT`, then selects prompt modes, normalized setup IDs, scopes,
categories, directions, and losses. Source datasets are not a notebook option;
all source datasets present in the selected manifests are included. With
`SETUP_IDS=None`, the evaluator
recursively processes every available setup under both `frozen_prompt/` and
`learnable_prompt/`; filters are applied only after the mounted inventory is
printed.

Both notebooks calculate thresholds automatically during their evaluation
run. For every target/category, clean image F1 and clean pixel F1 thresholds
are calibrated first, frozen, written to `thresholds.json`, and then reused for
all adversarial conditions. No separate threshold notebook is required.

Use `targets`, `scopes`, `prompt_modes`, `setup_ids`, `source_datasets`,
`categories`, `directions`, `loss_modes`, or `loss_formulations` to run a
subset. `max_conditions: 1` is useful for plumbing checks and must not be
reported as a complete benchmark.

### Several models in one run

A config names one `model`, or several under `models`
(`configs/multi_model.example.json`). Everything outside `models` is shared; a
model entry may set only `model_kwargs_by_target`, `batch_size`, `device`, and
its own `separated_output_root` / `separated_samples_output_root`. Anything else
- the attacks, filters, image size, metrics - is refused per model, so every
model of one run scores the same conditions and the results stay comparable.
Every model's config is validated, and existing results are checked, before the
first model loads. The models then run one after another; one that fails is
recorded and the next still runs, and the run exits with an error naming every
failed model. On Kaggle, mind the session limit when listing many models.

`<output_root>/evaluator_config.json` is written before the first model loads
and updated as each starts and finishes. It holds:

- `models`, and `per_model` with each model's regime, its own settings, status,
  start and finish times, error, the path of its `run_config_<model>.json`, and
  `outputs` - the resolved folders and files it writes (predictions, separated
  results, samples and archives are `null` or empty when switched off);
- `settings`: every shared setting (targets, scopes, filters, image size,
  thresholds, `output_root`, `attacks_root`, the extraction cache);
- `attack_settings`: one entry per evaluated bundle, in the generator's own
  words - the `setup`, `hyperparameters` and `execution` sections of its
  `generation_config.json` (optimiser, precision, margin top-k, hinge,
  momentum, surrogate layers) when the bundle has one, and for every bundle its
  manifest columns as `constant` values or `varying` ones, the latter per
  direction where each direction has one value (the margin top-k fraction);
- status, timestamps, host, GPU, torch/CUDA/Python versions, the evaluator's
  commit and the exact command line.

What only one model knows - the settings it actually loaded with, its upstream
repository commit and checkpoint hashes, its cohort counts - is in that
model's `run_config_<model>.json`. A second run into the same `output_root`
keeps the earlier record as `evaluator_config.<created time>.json`.

## Outputs

Every path below sits under a regime folder, `zero_shot/` or `few_shot/`, so a
shared `output_root` never interleaves the two. The regime is read from the
adapter's constructor - one that takes a `k_shot` or `shot` reference-set size
is few-shot - so it follows the adapter and needs no configuration.

```text
<output_root>/
  evaluator_config.json        # the whole run; written before any model loads
  extracted_attacks/           # ZIP cache shared by a multi-model run

<output_root>/<regime>/<model>/
  summary.csv
  category_metrics.csv
  per_image.csv
  summary_v2.csv               # V2, both directions at once (one row per pair)
  category_metrics_v2.csv
  thresholds.json
  run_config_<model>.json      # what only this model knows
  manifest_snapshot.json
  predictions/                 # only when save_predictions=true
  extracted_attacks/           # ZIP cache of a single-model run

<output_root>/<regime>/<model>_separated/
  setups/<settings>/<scope>/ep<budget>/<frozen_prompt|learnable_prompt>/
    datasets/<source>_to_<target>/
      numerical/           # CSV/JSON results for only this slice

<output_root>/<regime>/<model>_samples_separated/
  setups/<prompt_mode>/<setup_id>/datasets/<source>_to_<target>/<scope>/
    <threshold_mode>/<compact_condition>/<selection>__<protocol_id>/...

<output_root>/<regime>/<model>.zip
<output_root>/<regime>/<model>_separated.zip
<output_root>/<regime>/<model>_samples_separated.zip
```

The separated tree mirrors the generator's, so the same directory listing answers the same question on both sides; the dataset pair hangs below it, being an evaluation concept the generator has no level for. A bundle from the older flat tree is filed here too, its levels derived from the setup ID, so one results tree has one shape.

`summary.csv` has one row per condition and pixel-threshold mode.
`category_metrics.csv` contains directly computed category rows, and
`per_image.csv` retains exact IDs, predictions, attack eligibility/success,
pixel diagnostics, shifts, and realized norms. Low-resolution prediction maps
can optionally be saved as compressed NPZ files; full 518-pixel maps are used
for metrics regardless.

A summary over multiple target categories uses `category=__macro__`. A
single-category summary uses the actual category name. Cross-dataset category
details remain available in the standard `category_metrics.csv`, while their
dataset-wide rows in `summary.csv` remain macro summaries.

Every row also carries `prompt_ensemble_sha256` and `prompt_checkpoint_sha256`:
a frozen run hashes the prompt ensemble it encoded, a learnable run hashes the
checkpoint it loaded, and the other is empty. The setup ID names the prompt
family but not its contents, so without these a frozen run before and after an
ensemble change, or two learnable runs on different checkpoints, are
indistinguishable in the results despite being different attacks. Manifests
written before a hash existed leave its column empty.

The consolidated model directory remains the authoritative full-run result.
Samples are kept in their own consolidated directory, and both numerical
results and samples also receive independent input-shaped separated trees.
The numerical directories and separated sample directory are archived
automatically after a successful run. The redundant consolidated-sample ZIP
is intentionally not created because it contains the same sample files. The
disposable `extracted_attacks` input cache is excluded from the result ZIP.

Structured per-dataset sample conditions use the compact name
`<direction>__<loss_formulation>__<loss_mode>` because prompt, setup, dataset
pair, scope, and threshold are already present in parent directories.
Per-category and per-image conditions prefix the category to prevent naming
collisions. Flat consolidated sample exports retain the full condition ID.

### Qualitative samples

Each condition selects representative attacked images with two independent
families of criteria.

Threshold-based, ranked by the targeted pixel flip rate at the exported
threshold:

| selection | chosen because |
| --- | --- |
| `strongest_success` | highest targeted pixel flip rate among successful attacks |
| `median_success` | median successful attack, i.e. a typical rather than a best case |
| `worst_failure` | least-effective attack that still had pixels eligible to flip |

Threshold-free, needing no pixel threshold at all:

| selection | chosen because | drives |
| --- | --- | --- |
| `largest_score_shift` | largest directional image-score shift | image AUROC, image AP, image F1-max |
| `largest_map_shift` | largest directional anomaly-map shift | pixel AUROC, pixel F1-max, AUPRO |

Directional shifts are signed so that positive always means *toward the attack
target*. An image chosen by several criteria is exported once and carries every
reason. Because the threshold-free picks do not depend on any threshold, they
repeat identically across threshold modes; exporting a single
`qualitative_threshold_modes` entry avoids duplicating them.

Normal-to-anomalous examples use the same location-free top-k region as the
reported success metric; anomalous-to-normal examples use the ground-truth
anomaly region.

Every sample folder holds the clean and adversarial images, a x10 difference
image, both heatmaps and overlays, the ground-truth mask, the target-region
mask, both pixel predictions, the successful-flip map, a signed heatmap
difference, `metrics.json`, and a `description.md`. `metrics.json` repeats the
full per-image row plus a machine-readable `selection_reasons` list;
`description.md` is the human-readable version:

```markdown
# largest_score_shift - `test/bottle/good/001`

- **Condition**: `frozen_prompt__steps500_eps2__mvtec__mvtec__per_dataset__all__normal_to_abnormal__ce_focal_dice__global`
- **Direction**: normal_to_abnormal (source label 0 -> target label 1)
- **Image**: mvtec/bottle/good (ground-truth label 0)
- **Pixel threshold mode**: `fixed_0_5` (threshold 0.5)
- **Target region**: location-free top-k region

## Why this image was selected

- **largest_score_shift** (threshold-free): Largest threshold-free shift of the
  image score toward the target class (+0.000057) among 6 attacked images. This
  quantity needs no pixel threshold and is what drives image AUROC, image AP,
  and image F1-max.

## Before vs after

| quantity | clean | adversarial | change |
| --- | --- | --- | --- |
| image score | 0.437253 | 0.437311 | +5.73993e-05 |
| image prediction | 0 (normal) | 0 (normal) | unchanged |
| anomaly map mean | 0.437254 | 0.437311 | +5.74291e-05 |
| anomaly map max | 0.441194 | 0.444205 | +0.00301051 |

- targeted image success: **no**
- target-direction score shift: +5.73993e-05
- target-direction map shift: +5.73590e-05

## Targeted pixels in the location-free top-k region

- pixels in region: 53665
- eligible (clean-predicted as the source class): 53665
- flipped to the target class: 0 (0.00%)
- counted as a successful attack: **no**

## Perturbation

- realized L-inf: 0.08
- mean absolute change: 0.0238158
- PSNR: 30.54 dB
```

Sample volume grows with the number of conditions, not with the amount of data
behind them, so the `per_category` and `per_image` scopes would otherwise export
thousands of near-duplicate folders over the same images. `max_sample_conditions`
caps how many conditions keep samples, applied **per scope** and ranked by
targeted attack success rate, which no pixel threshold affects. Weaker
conditions are deleted as soon as a stronger one arrives, so at most that many
survive per scope and peak disk use stays bounded. Set
`save_qualitative_samples: false`, `write_separated_results: false`, or
`create_output_archives: false` to turn off an export. Custom destinations are
available through `separated_output_root` and
`separated_samples_output_root`.

## Adding another target model

Implement `ModelAdapter` in `src/fpeval/adapters/<name>.py`, decorate it with
`@register_adapter("<name>")`, and import it from `adapters/__init__.py`. The
adapter receives `[B,3,H,W]` RGB tensors in `[0,1]` plus category names and
returns one image score and one 2-D anomaly map per image. No attack, dataset,
threshold, or metric code needs to change.

Models whose official evaluation normalizes or fuses over a whole cohort
override the `postprocess_*` hooks instead of doing it inside `predict`. The
`*_with_reference` variants receive the frozen clean predictions, which is how a
cohort statistic stays fitted on clean data through the adversarial pass. The
score hooks are handed `map_mins`, `map_maxs`, and the postprocessed `maps`
themselves, so a model needing another map statistic — Bayes-PFL takes the mean
of the top-k pixels — can compute it without a second inference pass.

## Development checks

```bash
python -m pip install -e ".[dev]"
pytest
```
