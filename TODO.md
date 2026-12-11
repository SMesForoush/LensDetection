# Thesis Chapter 5: open work

This is the work still needed before the training and evaluation code matches the thesis design (Chapter 5, "Methods:
Training and Evaluation of Lens Classifiers"). Each item can be picked up on its own: it says what exists now, what to
change, which files to touch, what it depends on and how to check it is done.

**Working on an item:** set its `Status` to `in progress (<branch>)` when you start, and to `done (<PR link>)` when the
PR is open. If you find the item's description no longer matches the code, fix the description here in the same PR.

Last updated 2026-12-06: MIRAGE is the default training data since #25 (D1), the D3 threshold rule is implemented
(recall ≥ 0.90 on validation, both thresholds stored), and the remaining Roihu window is 6–11 December (timeline at the
end). The final experiments run on CSC Roihu, see "Where runs happen" and "Roihu phase".

---

## Context every agent needs

### The thesis design (what the code must end up doing)

1. **Train only on simulations, from random initialisation.** Use no pretrained weights in the main experiment. Since
   #25 (2026-12-06) the default simulation is **MIRAGE** (real DR1 host galaxies with an injected, simulated lensed
   arc); **PRISM** (fully simulated scenes) is kept as a comparison (`--train_data prism`). Which of the two is the
   main result is still to be confirmed with the supervisors (D1).
2. **Fix all model selection on synthetic data.** Early stopping, checkpoint choice and the decision threshold use only
   the validation split of the training simulation (MIRAGE: sky region 4; PRISM: its 15 % validation split).
3. **Use the real COSMOS-Web set only for external evaluation**, once, with the frozen model and frozen threshold.
   No real image label may influence training, checkpoint selection or the threshold. MIRAGE hosts are real DR1 pool
   galaxies of the training regions (some are look-alikes of the evaluation set), so for a MIRAGE model only the real
   images of the test region (region 0, `held_out_region`) are fully external; for a PRISM model every real image is.
4. **Compare three architectures:** a simple CNN baseline (LensNet), CMU DeepLens (ResNet) and EfficientNet-B0.
   TEGLIE is optional. GraViT is excluded.
5. **Train each architecture with 3–5 seeds** and report mean ± sd, plus bootstrap 95 % intervals over test images.
6. **Do a structured error analysis** of false positives and false negatives on the real set.

**What the code does today:** it trains, validates and tests on MIRAGE only by default (`--train_data mirage`, split by
sky region, #25); `--train_data prism` trains on PRISM only (C6), and `real`, `real+mirage` and `both` keep the
real-data split by sky region. Every model gets the same input (`--input_preset thesis`, C9). DeepLens and TEGLIE
train from random initialisation unless `--weights` is given (C11), and every from-scratch run uses one training recipe
(C13). The decision threshold is the highest one with validation recall ≥ 0.90 (D3, `--threshold_rule recall_target`);
the max-F2 threshold is stored next to it.

### Where runs happen

**Agreed with the supervisors at the progress review (about 2026-11-27):**
1. Set everything up for CSC Roihu and run the experiments there.
2. With the supercomputer available, run as many experiments as possible in about two weeks (until roughly
   2026-12-11), then submit.
3. Update the thesis with these results and add more figures.

So the **final results come from Roihu** (1× GH200 per job, Slurm). The laptop (Apple Silicon, `--gpu` = MPS) is for
smoke tests and quick checks only. The E18–E21 laptop runs stay as a pilot of the pipeline; do not mix laptop and Roihu
runs in one results table (MPS float32 vs CUDA mixed precision). The Roihu work is the "Roihu phase" section below.

The data paths default to the laptop (`datasets/sources.py`: `MIRAGE_DIR`, `PRISM_DIR`, `COSMOS_ROOT`,
`REAL_LENS_DIR`), anchored at `~/aalto/thesis`, so laptop runs need no path arguments, also from a git worktree. On
Roihu, `slurm/roihu_env.sh` sets them through the `LENSDET_*` variables (`LENSDET_MIRAGE_DIR`,
`LENSDET_PRISM_LENS_DIR` + `LENSDET_PRISM_NONLENS_DIR`, `LENSDET_COSMOS_ROOT`). **The MIRAGE images exist only on
Roihu** (built there by `scripts/build_mirage_images.py`); the laptop has no MIRAGE copy, so laptop smoke tests use
`--train_data prism`.

### Data

| Set | Content | Where |
|---|---|---|
| MIRAGE (synthetic, default since #25) | The collaborators' simulation (`mock-lens-modeling/datasets/README.md`): a real DR1 host galaxy, unchanged, plus a background galaxy lensed by an SIE + shear centred on it. Sources `mirage_lens` (host + lensed arc, label 1), `mirage_companion` (same host + same source unlensed, label 0), `mirage_host` (bare host, label 0). Each example has its host's sky region, so it is split by region like the real data (train 1–3, val 4, test 0; 13″ buffer). Host NaN pixels are kept and inpainted like a real cutout. Counts per split not yet recorded (`slurm/setup_roihu.sh` prints the index size). | **Roihu only.** Built once by `scripts/build_mirage_images.py --out "$LENSDET_MIRAGE_DIR"` from `mock-lens-modeling/datasets/mirage_v1_1/training_rows.csv`; `LENSDET_MIRAGE_DIR` = `/scratch/ituomine/COSMOS-WEB-LENS/lensdet_mirage/mirage_v1_1` (`mirage_index.csv` + images; ready-made v1.1 images are symlinked). The laptop default `~/aalto/thesis/mirage/mirage_v1_1` does not exist. |
| PRISM (synthetic) | 2,000 lenses = 80 base systems (`base_lens_id`) × 25 variations; 2,000 non-lenses (688 `central_galaxy`, 698 `galaxy_pair`, 614 `galaxy_group`). Shape (4, 300, 300) float32, MJy/sr, 0.03″/px, bands F115W, F150W, F277W, F444W = channels 0–3. Einstein radius 0.30–2.11″, median 0.53″. | Laptop: `/Users/sahel-smartly/aalto/thesis/prism/out/prism` (`npy/` + `cosmos_lens_training_catalog.csv` + `cosmos_nonlens_training_catalog.csv`); the `--prism_dir` default, for smoke tests. |
| PRISM on Roihu (final runs) | `.npz` files, lenses and non-lenses in separate folders; the non-lenses are 400 px (centre-cropped to 300). Counts, array names and catalogs not yet checked (run `slurm/setup_roihu.sh`). | `--prism_lens_dir /scratch/ituomine/COSMOS-WEB-LENS/prism_jwst_cosmosweb_v5/unified_npz`, `--prism_nonlens_dir /scratch/ituomine/COSMOS-WEB-LENS/prism_jwst_nonlens_8k_400px/unified_npz` (set by `slurm/roihu_env.sh`) |
| Real (COSMOS-Web DR1) | 277 lenses (`real_lens_confident` 78: COWLS M25 + S07–S12; `real_lens_calibration` 199: S03–S06) and 4,754 non-lenses (`lookalike` 2,608 hard negatives; `real_nonlens` 2,146 hand-checked). Same format as PRISM. | `datasets/cosmos_real_manifest.csv` (paths relative to `--cosmos_root`). Laptop (the defaults): `--cosmos_root cosmos_data` (look-alikes, non-lenses), `--real_lens_dir mock-lens-modeling/real_cowls_lenses` (lenses). (Roihu, not used: `--cosmos_root /scratch/ituomine/COSMOS-WEB-LENS/mock-lens-modeling`) |

The current real-data split by sky region (`--val_region 4 --test_region 0`) gives train 3,073 images (168 lenses),
val 973 (56), test 940 (48), with 45 dropped. The test region's 940 real images (48 lenses) are the `held_out_region`
set of `real_results.json`, the only fully external real set for a MIRAGE model.

### Code map

| File | Role |
|---|---|
| `datasets/sources.py` | Collects samples (`collect_from_args`) and splits them (`split_samples`). `--train_data mirage` (default) \| `prism` \| `real` \| `real+mirage` \| `both` picks the sources. MIRAGE and real data are split by sky region; PRISM 70/15/15, grouped by `base_lens_id` (on Roihu `tng_lens.halo_id`), under `--split_seed` (done in #7). `all_real_samples(args)` returns every real image, unsplit, for C8. Both return `(samples, quality_report)`: corrupted files are dropped first (C14). |
| `scripts/build_mirage_images.py` | Builds the MIRAGE images once (on Roihu) in the pipelines' layout: one `.npy` per example plus `mirage_index.csv` (label, sky region, `near_regions`), from `mock-lens-modeling/datasets/<dataset>/training_rows.csv`; `--limit N` for a smoke subset (#25). |
| `datasets/quality.py` | Finds corrupted files (unreadable, wrong shape, > 50 % NaN/inf, all zero) before training, cached per data directory in `file_qc.json` (C14). |
| `pipelines/evaluate_real.py` | C8: scores all real images with a checkpoint at its frozen validation threshold and writes `real_predictions.csv` + `real_results.json` (with bootstrap `ci95`, C15) + `real_{roc,pr}_curve.csv`. For runs trained on MIRAGE or real data it adds `held_out_region`: the same blocks over the real images of the run's `--test_region` only (#25). It also reports compact metrics at every stored threshold rule (`at_threshold_alternatives`, D3). |
| `scripts/run_seeds.sh`, `scripts/aggregate_runs.py` | C16: train models × seeds into `results/<model>/seed_<s>/` (resumable), then mean ± sd per model and set as CSV and LaTeX `tabular`. Sets: `mirage_test`, `prism_test`, `real`, `real_confident`, `real_calibration`, `real_heldout`, `real_heldout_confident` (the last two from `held_out_region`). `--threshold_rule <name>` aggregates at another stored threshold (D3). |
| `scripts/error_analysis.py` | C17: picks the median-ROC-AUC seed per architecture, samples its real-data FP/FN, renders a blind gallery and writes an empty coding sheet plus the cross-model overlap table. `--subset test_region` (the default for MIRAGE/real-trained runs) restricts the choice and the errors to each run's held-out test region. |
| `datasets/base.py` | `LensDatasetMemoryEfficient`: loads `.npy`, pads or crops to 4×300×300, inpaints NaN/inf, clips at ±10× the 99.9th percentile of \|x\|. |
| `datasets/transforms.py` | `ModelInputTransform`: band selection → resize → intensity scaling (`unit_asinh`, `unit_linear`, `teglie`, `zscale`, `none`) → optional ImageNet norm → optional D4 augmentation. `ModelInputTransform.thesis_default()` is the shared D4 input (`--input_preset thesis`, default; C9). |
| `pipelines/common.py` | Shared runner `run_finetuning`, plus `binary_metrics` (with FPR and prevalence), `bootstrap_ci` and `save_curves` (C15), the threshold rules (`validation_thresholds`: `recall_target_threshold`, `best_f2_threshold`; D3), `save_predictions` and `build_arg_parser`, whose defaults are the thesis training recipe (C13); `parse_args_with_recipe` switches pretrained runs to `FINETUNE_RECIPE`. |
| `pipelines/lensnet.py`, `deeplens.py`, `teglie.py`, `gravit.py`, `efficientnet.py` | One script per model, built on `run_finetuning`. LensNet (C10) and EfficientNet-B0 (C12) train from scratch with the D4 input. DeepLens and TEGLIE train from scratch without `--weights` (C11); GraViT always loads its weights. |
| `pipelines/load.py` | Rebuilds a saved model (pipelines or `train.py` LensNet) and its transform from `best_model.pth`; `frozen_threshold` reads its validation threshold. |
| `train.py` | **Legacy** LensNet loop that does not use `run_finetuning` (kept to reproduce the pilot runs). Use `pipelines/lensnet.py`. |
| `scripts/gradcam.py` | Grad-CAM of the lens score for rows of a predictions CSV, from any checkpoint (moved out of `train.py` in C10, for E21). |
| `models/*.py` | Architectures: `lensnet.py` (1,753,570 params), `deeplens.py` (3,557,281 at 300 px), `teglie.py` (3,193,889), `efficientnet.py` (timm EfficientNet-B0, 4,010,398), `gravit.py`. |
| `slurm/finetune.sh`, `slurm/submit.sh` | Roihu job-array task (1× GH200, calls `scripts/run_seeds.sh` for one (model, seed)) and its submitter (R26). `slurm/roihu_env.sh`, `slurm/setup_roihu.sh`: environment and one-time setup. |
| `scripts/data_checksums.py`, `scripts/sync_roihu.sh` | Data checksum list and comparison (laptop list: `datasets/data_checksums_laptop.csv`); copy Roihu results back (R26). |
| `../Master-thesis/sections/*.tex` | Thesis text (`data.tex`, `methodology.tex`, `literature.tex`, `introduction.tex`). |

### Conventions

- On the laptop, use the repo venv: `.venv/bin/python` (Apple MPS with `--gpu`, Python 3.14, PyTorch 2.15). On
  Roihu, use the `python-pytorch` module through `slurm/finetune.sh` (R26).
- For smoke tests on the laptop, use the local PRISM copy with `--train_data prism --max_samples_per_class 100
  --epochs 2` (the default, MIRAGE, is only on Roihu; there, `scripts/build_mirage_images.py --limit N` makes a small
  subset).
- **Never use test labels for any choice** (threshold, checkpoint, hyperparameter), and never use real-data labels for
  anything except the final evaluation.
- Keep `--split_seed` fixed (default 42) across all final runs. Only `--seed` varies between repetitions.
- Every run writes `system_info.json`, `training_history.json`, `test_results.json`, `data_quality_report.json` and
  `{validation,test}_predictions.csv` to `--output_dir`. Keep that contract, because later items read those files.

### Dependency order

```
Decisions D1–D5 (supervisor) ──► C6 PRISM-only mode ──► C8 real-data evaluation ──► E20 ──► E21
                                  C9 shared transform ─┐
                                  C10 LensNet → shared runner + augmentation
                                  C11 DeepLens from scratch, C12 EfficientNet ─┤
                                  C13 shared recipe ───┘──► E18 smoke test ──► E19 final runs on the laptop (needs C16)
C14, C15, C16, C17 can be done in parallel at any time.

Roihu phase:
D3 threshold rule (implemented) ─┐
MIRAGE data (#25, build on Roihu) ┤
R26 Roihu setup ─────────────────┴──► E27 MIRAGE matrix + PRISM comparison ──► E28, E30–E32 ──► W33 figures ──► W34
R29 config-aware real evaluation (mostly done in #25) ──► E29 training-data configurations ─┘
```

---

## Decisions (confirm with supervisor before coding the parts they affect)

### D1. Train on simulations only; use real data only for evaluation
- **Status:** Done for "simulations only". **Open:** which simulation is the main result (MIRAGE or PRISM).
- **Affects:** C6, C8, C13, E19, E27, W22, W24
- **Question:** Confirm that the final experiment trains and validates only on PRISM and evaluates once on all real
  cutouts. The thesis RQs (`introduction.tex`, RQ1–RQ4) already assume this; the code currently does the opposite.
- **Default if no answer:** yes. Everything below assumes it.
- **Decision:** Will do the final experiments only on PRISM. keep the rest of experiments as just side experiments.
- **Update (2026-12-06, #25):** the default training data is now **MIRAGE** (`--train_data mirage`: real DR1 hosts +
  injected simulated arcs, split by sky region), and PRISM (`--train_data prism`) is kept as a comparison. For a MIRAGE
  model only the real images of the test region are fully external (`held_out_region`), because its hosts are real
  pool galaxies of the training regions. **To do:** confirm with the supervisors which one is the main result (and so
  which real set is the headline: `real_heldout` for MIRAGE, `real` for PRISM). E27 runs both, so the runs do not wait
  for the answer, but W34 does.

### D2. What the baseline is
- **Status:** Done
- **Affects:** C10, W24
- **Question:** `literature.tex` says the baseline is "modelled on the compact, published CNN of Schaefer et al. (2018)".
  LensNet (`models/lensnet.py`) is a generic five-block VGG-style CNN, not that network. Either keep LensNet and
  rewrite the sentence, or port the Schaefer et al. CNN.
- **Decision:** keep LensNet and rewrite the sentence.


### D3. Threshold objective
- **Status:** implemented with the default (recall ≥ 0.90), both thresholds stored; **pending supervisor
  confirmation**. Branch `claude/d3-threshold-rule`.
- **Affects:** C6 (threshold function), C8
- **Question:** The proposed rule is **the highest threshold whose recall on the validation split is ≥ 0.90**. Recall
  and FPR do not depend on class prevalence, so this choice carries over to the imbalanced real set. Maximising F2,
  which the code did until now (E19), does not carry over, because precision depends on prevalence.
- **Default:** recall ≥ 0.90. Decide before any real-data result exists.
- **Implemented:** `--threshold_rule {recall_target,max_f2}` (default `recall_target`) and `--target_recall` (default
  0.90) in `build_arg_parser` and `train.py`, so the rule is part of the recorded arguments. The recall threshold is
  exact, not on a grid: with the validation lens scores sorted from high to low, it is the k-th score,
  k = ceil(0.90 × lenses) (`pipelines/common.py::recall_target_threshold`). Every run computes both rules on the
  validation split (`validation_thresholds`) and stores `threshold`, `threshold_rule` (e.g.
  `recall_ge_0.90_on_validation`) and `threshold_alternatives` (`{max_f2_on_validation: t, recall_ge_0.90_on_validation:
  t}`) in `best_model.pth` and `test_results.json`; `test_results.json` adds `at_threshold_alternatives` (recall,
  specificity, FPR, precision, F1 on validation and test per rule). `evaluate_real` reports the same compact metrics at
  every stored threshold (`at_threshold_alternatives` in `real_results.json`, also for `held_out_region`), and
  `scripts/aggregate_runs.py --threshold_rule max_f2_on_validation` aggregates at the other one, so the thesis can show
  both without retraining. E19 checkpoints (max F2, no alternatives) still evaluate unchanged.
- **If the supervisors choose max F2 instead:** submit with `-- --threshold_rule max_f2`, or keep the runs and report
  the stored max-F2 numbers. A different recall target needs no retraining either, only a re-scoring of the saved
  `validation_predictions.csv` (not scripted).

### D4. One input size and one intensity normalisation for all models
- **Status:** Done
- **Affects:** C9, C11, C12
- **Question:** Today LensNet sees raw MJy/sr at 300 px, DeepLens uses ZScale at 101 px, TEGLIE a robust clip at
  101 px, and GraViT asinh at 224 px. Downsampling 300 → 101 px gives about 0.089″/px, so a 0.53″ Einstein radius spans
  only about 6 px.
- **Decision:**  300 × 300 px, bands in their natural order 0,1,2,3, and `unit_asinh` (per band, per image, 0.5–99.5
  percentile, asinh softening 0.1) for every model.

### D5. Number of seeds, and whether PRISM is big enough
- **Status:** Done
- **Affects:** C16, E19
- **Question:** 5 seeds per architecture (3 if compute time is short). Also: with only 80 base lens systems, the synthetic
  test set has 12 systems (300 lens images). Should the PRISM authors be asked for more base systems?
- **Default:** 5 seeds, and ask for more systems in parallel.
- **Decision:** 3 seeds, and stay with the 12 systems for now, because of computation limits (all runs are on the
  laptop).
- **Revisit (2026-11-28):** with Roihu available, the Roihu phase plans 5 seeds for the main matrices (E27, E29).
  Confirm with the supervisors.

---

## Code changes (`LensDetection` repo)

### C6. PRISM-only training mode
- **Status:** done ([SMesForoush/LensDetection#9](https://github.com/SMesForoush/LensDetection/pull/9)). The grouped split shipped in #7. `--train_data {prism,real,both}` (default
  `prism`, logged as a warning when not given; `--include_prism` = `both`) is in `add_data_arguments`; `--prism_dir`
  defaults to the PRISM data (since 2026-11-21 the laptop copy, before that Roihu's). `system_info.json` and `test_results.json` record `train_data` and
  `split_seed`, and `test_results.json` adds `split_sizes`. `slurm/finetune.sh` takes `TRAIN_DATA` (default `prism`).
  The full PRISM-only LensNet run logged 2,801/600/599 (1,400/300/300 lenses, 56/12/12 systems) and no real images.
- **Depends on:** D1
- **Files:** `datasets/sources.py`, `pipelines/common.py`, `train.py`, `slurm/finetune.sh`, `README.md`
- **Now:** `collect_from_args` always loads the real manifest, and `split_samples` always puts real images in
  train/val/test. `--include_prism` only *adds* PRISM.
- **To do:**
  1. Add a data-mode argument to `add_data_arguments`, for example `--train_data {real,prism,both}`. Its default should
     become `prism`, but changing an existing default affects old scripts, so log it clearly.
  2. With `prism`: do not load the real manifest for training at all, and make `split_samples` return only the PRISM
     splits. `--val_region` and `--test_region` are then unused, so skip their check.
  3. Keep the real manifest loadable on its own for C8: a function that returns all real samples, unsplit.
  4. In `run_finetuning` and `train.py`, record the data mode and the split seed in `system_info.json` and
     `test_results.json`.
  5. Add a `TRAIN_DATA` variable to `slurm/finetune.sh`.
- **Done when:** a 2-epoch smoke run with PRISM only logs train/val/test = 2,801/600/599 (1,400/300/300 lenses) and no
  real images. `system_info.json` shows the mode. Real-data runs still work with `--train_data real`.

### C7. No test-set threshold tuning
- **Status:** done in #7 (`train.py` now uses `best_f2_threshold` on validation); follow-up done (D3 rule).
- **Follow-up:** once D3 is decided, replace `best_f2_threshold` with the agreed rule, for example
  `threshold_for_recall(y_val, s_val, target=0.90)` in `pipelines/common.py`. Use it in both `run_finetuning` and
  `train.py`, and save the threshold **inside `best_model.pth`** (key `threshold`) as well as in `test_results.json`,
  so that C8 can read it.
- **Done when:** the follow-up is merged and a run's checkpoint contains `threshold` and `threshold_rule`.
- **Partly done in C8:** checkpoints already store `threshold` and `threshold_rule` (`THRESHOLD_RULE` in
  `pipelines/common.py`). What is left is the D3 rule itself: swap `best_f2_threshold` and `THRESHOLD_RULE` together.
- **Follow-up done** (branch `claude/d3-threshold-rule`, see D3): `validation_thresholds` replaces the single rule in
  `run_finetuning` and `train.py`; `THRESHOLD_RULE` is gone. A 2-epoch PRISM smoke run stored `threshold`,
  `threshold_rule = recall_ge_0.90_on_validation` and both `threshold_alternatives` in `best_model.pth`.

### C8. Real-data evaluation script
- **Status:** done ([SMesForoush/LensDetection#11](https://github.com/SMesForoush/LensDetection/pull/11)). `pipelines/evaluate_real.py`. `run_finetuning` and
  `train.py` now save the validation threshold in `best_model.pth` (`threshold`, `threshold_rule` =
  `max_f2_on_validation`, a constant in `pipelines/common.py`), so C8 no longer waits for the C7 follow-up. Only the
  rule itself still changes with D3 (now done: the default is `recall_ge_0.90_on_validation`, and the script also
  reports the stored max-F2 threshold). `train.py` checkpoints also carry `model_name`/`model_config`/`transform`, and
  `load.py` rebuilds older LensNet checkpoints from their `args`, so C8 does not wait for C10 either. Older runs fall back
  to the threshold in their `test_results.json` (only if chosen on validation, and only for the same epoch).
  Smoke-tested on 2-epoch LensNet and DeepLens PRISM runs: 5,031 images scored (277 + 4,754).
- **Depends on:** C6, C7 follow-up
- **Files:** new `scripts/evaluate_real.py` (or `pipelines/evaluate_real.py`), which reuses `pipelines/load.py` and
  `binary_metrics`
- **To do:**
  1. Input: a run directory (or `best_model.pth`), plus the data arguments (`--cosmos_root` and the `--real_*_dir`
     overrides).
     Get the real images with `samples, quality_report = datasets.sources.all_real_samples(args)` (unsplit, no
     `--max_samples_per_class`, corrupted files dropped).
  2. Load the model and its stored transform with `pipelines/load.py::load_finetuned`. LensNet from `train.py` has a
     different checkpoint format, so either handle both or do C10 first.
  3. Read the frozen threshold from the checkpoint. **There must be no threshold argument**, and the script must not
     read validation data.
  4. Score all 5,031 real cutouts. Write `real_predictions.csv` (same columns as `save_predictions`) and
     `real_results.json` with metrics:
     - overall
     - per source (`real_lens_confident`, `real_lens_calibration`, `lookalike`, `real_nonlens`)
     - per lens tier: confident lenses + all non-lenses, and calibration lenses + all non-lenses
  5. Also report `prevalence` (lens fraction) and the random-classifier PR-AUC (= prevalence) next to every PR-AUC.
- **Done when:** running it on a smoke-test checkpoint writes both files, and the counts add up to 277 + 4,754.

### C9. One shared input transform and size
- **Status:** done ([SMesForoush/LensDetection#15](https://github.com/SMesForoush/LensDetection/pull/15)). `--input_preset {thesis,native}` (default `thesis`) in
  `train.py` and every pipeline. `thesis` = `ModelInputTransform.thesis_default()` (`THESIS_TRANSFORM` in
  `datasets/transforms.py`: bands 0,1,2,3, 300 px, `unit_asinh` 0.5–99.5 %, softening 0.1); with it, a `--bands`,
  `--image_size` or `--resize_mode` that differs is an error. `native` = each model's published input (LensNet raw,
  TEGLIE/DeepLens 2,3,1,0 at 101 px, GraViT 3 bands at 224 px; GraViT only supports `native`). `system_info.json`
  records `input_preset` and `transform` (now also from `train.py`); `slurm/finetune.sh` takes `INPUT_PRESET`.
  DeepLens and TEGLIE weights are optional since C11.
- **Depends on:** D4
- **Files:** `datasets/transforms.py`, `pipelines/*.py`, `train.py`
- **Now:** each pipeline builds its own `ModelInputTransform` with a different scaling, size and band order.
  `pipelines/lensnet.py` (C10) already uses the D4 transform as its own default; the legacy `train.py` uses no transform
  (raw MJy/sr; its pilot run collapsed and predicted every image as a lens).
- **To do:** add a single default (for example `ModelInputTransform.thesis_default()`, or defaults in
  `build_arg_parser`) set to the D4 choice, and use it in every from-scratch run. Keep the model-specific settings
  (ZScale, 2,3,1,0 order) reachable only behind an explicit flag for the pretrained side experiment. Record the transform
  config in `system_info.json`, which `run_finetuning` already does.
- **Done when:** the `system_info.json` `transform` entries of all three architectures are identical.

### C10. LensNet in the shared runner, with augmentation
- **Status:** done ([SMesForoush/LensDetection#14](https://github.com/SMesForoush/LensDetection/pull/14)). `pipelines/lensnet.py` trains LensNet from random
  initialisation through `run_finetuning` (no per-model recipe overrides; `--augment` turns on D4 flips/rotations) with
  the D4 input: bands 0,1,2,3, 300 px, `unit_asinh` 0.5–99.5 %, softening 0.1 (`--scaling none` = raw MJy/sr, as
  `train.py`). `load.py` already knew `"lensnet"`, so pipeline checkpoints reload unchanged. `train.py` stays as legacy
  (README and a log warning say so). Grad-CAM moved to `scripts/gradcam.py`, which reads a predictions CSV and any
  checkpoint; its LensNet default layer is now `pool5`, because `conv5` (before BN/ReLU) gave all-zero maps.
  `slurm/finetune.sh` takes `MODEL=lensnet`.
  Smoke run (`--augment --max_samples_per_class 100 --epochs 2`, MPS): about 6 s per epoch after the first, all
  standard outputs written, `load_finetuned` reproduces the saved test scores (max diff 4e-8), and
  `evaluate_real` scores 5,031 real images (277 + 4,754).
- **Depends on:** D2 (if the baseline changes, port that model instead)
- **Files:** new `pipelines/lensnet.py`, `pipelines/load.py`, and possibly the retirement of `train.py`
- **Now:** `train.py` is a separate loop with its own early stopping, metrics, cosine warm restarts and no augmentation.
  This makes LensNet hard to compare fairly with the other models.
- **To do:** add `pipelines/lensnet.py` that builds `models.lensnet.LensNet` and calls `run_finetuning`, as
  `pipelines/teglie.py` does. Add `"lensnet"` to `pipelines/load.py::build_architecture`. Then either leave `train.py`
  as legacy (say so in the README) or delete it. Grad-CAM from `train.py` is worth keeping for E21: move it to a small
  script.
- **Done when:** `python -m pipelines.lensnet --augment ...` runs for 2 epochs and writes the standard outputs, and
  `load_finetuned` reloads it.

### C11. CMU DeepLens from scratch
- **Status:** done ([SMesForoush/LensDetection#17](https://github.com/SMesForoush/LensDetection/pull/17)). `--weights` is optional in `pipelines/deeplens.py` and `pipelines/teglie.py`.
  Without it neither `load_keras_h5` nor `freeze_modules` runs, `--freeze_stages` > 0 is an error, the log says
  `training ... from random initialisation`, and `system_info.json` records `"pretrained": null`. The input is the
  `--input_preset` transform (default `thesis`, C9). `slurm/finetune.sh` takes `PRETRAINED` (default `0` = from
  scratch; `1` adds the published weights). Smoke runs (PRISM, 100 per class, 2 epochs, no weights): DeepLens
  3,557,281 trainable parameters, TEGLIE 3,193,889; both reload with `load_finetuned`. The `--weights` path still
  loads and freezes as before.
- **Files:** `pipelines/deeplens.py`, `slurm/finetune.sh`
- **Now:** `--weights` is `required=True` and `load_keras_h5` is always called, so the model only fine-tunes.
- **To do:** make `--weights` optional. Without it, skip `load_keras_h5` and `freeze_modules`, record
  `"pretrained": null`, and use the shared transform and size (C9) instead of ZScale at 101 px. The dense head depends on
  input size (3×3×512 at 101 px, 9×9×512 at 300 px), and `CMUDeepLens(image_size=...)` already handles that. Do the same
  for `pipelines/teglie.py` if TEGLIE stays in as the optional model.
- **Done when:** `python -m pipelines.deeplens --output_dir ... --max_samples_per_class 100 --epochs 2` runs with no
  weights file and logs about 3.56 M trainable parameters.

### C12. EfficientNet-B0 pipeline
- **Status:** done ([SMesForoush/LensDetection#16](https://github.com/SMesForoush/LensDetection/pull/16)). `pipelines/efficientnet.py` + `models/efficientnet.py`:
  timm `efficientnet_b0`, `pretrained=False`, `in_chans=4`, 2 logits, 4,010,398 parameters; `--dropout` and
  `--drop_path_rate` default to the B0 paper's 0.2. Only `--input_preset thesis` (native is refused); no per-model
  `set_defaults`, so C13 sets its recipe in `build_arg_parser`. `system_info.json` records `"pretrained": null`.
  `load.py` rebuilds `"efficientnet"`. `slurm/finetune.sh` has an `efficientnet` case
  (`MODEL=efficientnet sbatch slurm/finetune.sh --augment`). Smoke test (MPS, `--max_samples_per_class 100 --epochs 2 --augment`): about 12 s/epoch on 137
  training images after the first, train loss 1.70 → 0.92; `load_finetuned` reproduces the saved test probabilities
  to 2e-7.
- **Files:** new `pipelines/efficientnet.py` (optionally `models/efficientnet.py`), `pipelines/load.py`,
  `slurm/finetune.sh`, `README.md`
- **To do:** use `timm.create_model("efficientnet_b0", pretrained=False, in_chans=4, num_classes=2)`, which gives
  4,010,398 parameters. `timm` is already in `requirements-finetune.txt`. `head_params` = the parameters of
  `model.get_classifier()`. Use the shared transform (C9), call `run_finetuning`, and add `"efficientnet"` to
  `build_architecture` in `load.py`. Add a case to `slurm/finetune.sh`.
- **Done when:** a 2-epoch smoke run works and `load_finetuned` reloads the checkpoint.

### C13. One shared training recipe
- **Status:** done ([SMesForoush/LensDetection#19](https://github.com/SMesForoush/LensDetection/pull/19)). The `build_arg_parser` defaults are the thesis recipe: cross-entropy with
  `--class_weighting none` and label smoothing 0, AdamW lr 1e-3, weight decay 1e-4, 1-epoch warm-up + cosine, batch
  64, at most 50 epochs, `--augment` on by default (`--no-augment`), early stopping (patience 10) and checkpoint
  selection on the validation loss (`SELECTION_RULE = "min_val_loss"`); `--min_specificity` is gone. LensNet,
  DeepLens, TEGLIE and EfficientNet set no recipe defaults of their own. Pretrained runs (`--weights`, GraViT) go
  through `parse_args_with_recipe`, which applies `FINETUNE_RECIPE` (the pre-C13 shared values) plus each model's old
  fine-tuning values. `system_info.json` and `test_results.json` record `recipe` and `selection`. Smoke runs
  (MPS, 100 per class, 2 epochs) of LensNet, DeepLens and EfficientNet-B0: `system_info.json` `arguments` differ only
  in model flags (`dropout`, `drop_path_rate`, `freeze_stages`, `weights`, `image_size`, and the input flags that only
  apply with `--input_preset native` or LensNet's `--scaling`), `transform` is identical, and all three reload with
  `load_finetuned`. `slurm/finetune.sh` no longer passes `--min_specificity` (it would not parse).
- **Depends on:** D1, C10
- **Files:** `pipelines/common.py` (`build_arg_parser` defaults, `run_finetuning`), and the per-model
  `p.set_defaults(...)` calls
- **Now:** the recipes differ. Learning rate is 1e-4 everywhere (a fine-tuning value); weight decay is 1e-2 or 1e-4;
  there are class weights and label smoothing 0.1; early stopping is on F2 at 0.5 with a specificity floor; max epochs is
  50 or 100.
- **To do:** make the thesis recipe the default for from-scratch runs:
  - cross-entropy with no class weights (PRISM is 1:1) and label smoothing 0
  - AdamW, lr 1e-3, weight decay 1e-4, 1-epoch warm-up then cosine decay
  - batch 64, at most 50 epochs
  - early stopping with patience 10 on **validation loss**, keeping the lowest-loss checkpoint; remove the
    `min_specificity` gate from checkpoint selection
  - PyTorch default initialisation and augmentation on

  Remove the per-model overrides (`set_defaults(learning_rate=1e-4, ...)`) for from-scratch runs. Any tuning is a
  separate, labelled extension.
- **Done when:** `system_info.json` `arguments` match across the three architectures except for model-specific
  architecture flags.

### C14. Drop corrupted files instead of zero images
- **Status:** done ([SMesForoush/LensDetection#10](https://github.com/SMesForoush/LensDetection/pull/10)). New `datasets/quality.py` checks every file in `collect_from_args`
  and `all_real_samples` (before subsampling), cached per data directory in `file_qc.json`, and drops unreadable,
  wrong-shape, > 50 % NaN/inf and all-zero files. Both runners log `dropped N corrupted files` per source, write
  `data_quality_report.json` and add `dropped_corrupted` to `test_results.json`. `__getitem__` raises instead of
  returning zeros. train.py's old sampled QC report at the end of a run is gone. Local data: 0 of 4,000 PRISM and 0 of
  5,031 real files dropped.
- **Files:** `datasets/base.py` (around lines 231–255 and 275), `datasets/sources.py`, possibly a check script
- **Now:** an image with > 50 % invalid pixels, or one that fails to load, is returned as an all-zero tensor that keeps
  its label (line 275 even returns label 0).
- **To do:** find bad files **before** training (a pass in `collect_from_args`, or a cached `bad_files.json` per data
  directory), drop them from the sample list, and log and save the count per source. Keep the inpainting for files with
  ≤ 50 % invalid pixels. Make `__getitem__` raise instead of returning zeros, so a silent failure can't happen.
- **Done when:** runs log `dropped N corrupted files` per source, and no all-zero tensors reach the model.

### C15. Missing metrics: FPR, bootstrap intervals, curves
- **Status:** done ([SMesForoush/LensDetection#20](https://github.com/SMesForoush/LensDetection/pull/20)). `binary_metrics` returns `fpr` and
  `prevalence` (so every metrics block has them; `evaluate_real.with_baseline` no longer computes its own).
  `bootstrap_ci(y_true, y_score, threshold, n=2000, seed=0)` in `pipelines/common.py` resamples lenses and non-lenses
  separately at the fixed threshold and returns `{metric: [low, high]}` (2.5/97.5 percentiles) for recall,
  specificity, FPR, precision, F1, ROC-AUC and PR-AUC; a metric whose class is missing is `null`. It is stored as
  `test.ci95` in `test_results.json` and as `ci95` in the `overall` and `per_tier` blocks of `real_results.json`; both
  files record the settings under `bootstrap`. `save_curves` writes `roc_curve.csv` (`fpr,tpr,threshold`) and
  `pr_curve.csv` (`recall,precision,threshold`) for the test set, and `evaluate_real` writes `real_roc_curve.csv` /
  `real_pr_curve.csv`. The logged test and real results show the intervals. Legacy `train.py` is unchanged. Smoke run
  (LensNet, 100 per class, 2 epochs, MPS): all files written; the bootstrap adds about 1 s per run on the test split
  and about 8 s to `evaluate_real` (3 blocks of 5,031 images).
- **Files:** `pipelines/common.py::binary_metrics`, `run_finetuning`, and C8's script
- **To do:**
  1. Add `"fpr": fp / (fp + tn)` and `"prevalence": mean(y_true)` to `binary_metrics`.
  2. Add `bootstrap_ci(y_true, y_score, threshold, n=2000, seed=0)`: stratified by class, it returns 95 % percentile
     intervals for recall, specificity, FPR, precision, F1, ROC-AUC and PR-AUC. Store them under `"ci95"` in
     `test_results.json` and `real_results.json`.
  3. Save ROC and PR curve points (`roc_curve.csv`, `pr_curve.csv`) per run, so C16 can overlay seeds. A plotting helper
     can come later.
- **Done when:** `test_results.json` contains `fpr`, `prevalence` and `ci95`, and the curve CSVs exist.

### C16. Multi-seed driver and aggregation
- **Status:** done ([SMesForoush/LensDetection#21](https://github.com/SMesForoush/LensDetection/pull/21)). `scripts/run_seeds.sh` (defaults: `lensnet deeplens efficientnet` × seeds `0 1 2`,
  split seed 42, `--gpu`; `--models`, `--seeds`, `--split_seed`, `--results`, `--real` to also run
  `pipelines.evaluate_real`, `--cpu`, `--dry_run`; arguments after `--` go to every run and may not set `--seed`,
  `--split_seed` or `--output_dir`). It skips a (model, seed) with a `test_results.json` (and, with `--real`, with a
  `real_results.json`), keeps going after a failed run and lists the failures at the end (exit 1). From a worktree it
  uses the main checkout's `.venv`. `scripts/aggregate_runs.py` reads the model and seed from `system_info.json`
  (else the `<model>/seed_<s>` path) and writes `metrics_long.csv`, `summary.csv` (mean, sample sd, min, max),
  `runs.csv` and `summary_<set>.tex` for the sets `prism_test` (only `--train_data prism` runs), `real`,
  `real_confident` and `real_calibration`; FPR and prevalence come from the results files (C15), or from the confusion matrix for
  older runs. Smoke test (LensNet, seeds 0 and 1, 100 per class, 2 epochs, `--real`): both runs trained and scored 5,031
  real images; a second call skipped both; the aggregator printed mean ± sd and wrote the four `.tex` snippets.
- **Depends on:** D5. Most useful after C6, C9–C13.
- **Files:** new `scripts/run_seeds.sh` (a plain sequential loop on the laptop), new `scripts/aggregate_runs.py`
- **To do:**
  1. The driver loops over models × seeds and writes to `results/<model>/seed_<s>/`. It uses one fixed `--split_seed`,
     and only `--seed` varies. Runs go one after another on the laptop's GPU; skip a (model, seed) whose
     `test_results.json` already exists, so the loop can be stopped and resumed. No Slurm.
  2. The aggregator reads every `test_results.json` (and `real_results.json` once C8 exists) and writes a long CSV
     (model, seed, set, metric, value) plus a mean ± sample-sd table per model and set, as CSV and as a LaTeX `tabular`
     snippet for the thesis.
- **Done when:** with two seeds of one smoke-test model, the aggregator prints mean ± sd and writes the `.tex` snippet.

### C17. Error-analysis tools
- **Status:** done ([SMesForoush/LensDetection#13](https://github.com/SMesForoush/LensDetection/pull/13))
- **Depends on:** C8
- **Files:** new `scripts/error_analysis.py`
- **To do** (the procedure is in doc section 5.9):
  1. For each architecture, pick the seed whose real-data ROC-AUC is the median of its seeds.
  2. Extract FP and FN at the frozen threshold from `real_predictions.csv`.
  3. Sample: take all FN. Take all FP if there are ≤ 150; otherwise draw 150 at random with a fixed seed, stratified by
     source (look-alike vs hand-checked).
  4. Render a gallery: a Lupton asinh RGB (R = F444W, G = F277W, B = (F115W + F150W)/2) plus the four single bands per
     object, **with no model score shown** (blind coding).
  5. Write a coding-sheet CSV with columns: object id, source, error type, p(lens) per model, primary category,
     secondary category, notes.
  6. Write a cross-model overlap table (errors made by all models vs errors made by only one).
  - Added after #25: `--subset {all,test_region}`. For runs trained on MIRAGE or real data (the final runs) only the
    real images of the run's test region are external, so `test_region` (their default) picks the median seed by the
    `held_out_region` ROC-AUC and takes the FP/FN from that region only; `all` (default for PRISM-only runs) is the
    original behaviour. The subset and region are written to `error_analysis.json` and a `region` column.

  Provisional categories:
  - FP: spiral/ring structure; interacting/merging; neighbouring objects; artefacts; ambiguous; other
  - FN: weak/faint arcs; partial/small arcs; poor lens–source contrast; complex foreground; ambiguous/low quality; other
- **Done when:** running it on smoke-test outputs writes the gallery PNGs, an empty coding sheet and the overlap table.

---

## Experiments

### E18. Smoke test every model
- **Status:** done (2026-11-21, laptop, MPS, seed 0, split seed 42; outputs in `results/e18/`).
  - Smoke run (`scripts/run_seeds.sh --seeds 0 --results results/e18/smoke --real -- --max_samples_per_class 100
    --epochs 2`, 136/30/34 PRISM images): LensNet, DeepLens and EfficientNet-B0 trained, wrote every output
    (including `real_results.json` for all 5,031 real images) and reloaded with `load_finetuned`. On 8 test images,
    the reloaded models' P(lens) matched `test_predictions.csv` to within 2e-7. With 3 batches per epoch, the losses
    were too noisy to judge, so the full-data runs below were the loss check.
  - Full PRISM, 2 epochs (`--results results/e18/timing -- --epochs 2`, 2,801/600/599 images):

    | Model | Train loss, epoch 1 → 2 | Val loss, epoch 1 → 2 | Epoch 1 | Epoch 2 |
    |---|---|---|---|---|
    | LensNet | 0.468 → 0.432 | 0.496 → 2.53 | 36 s | 20 s |
    | DeepLens | 0.620 → 0.244 | 0.829 → 0.543 | 341 s | 732 s |
    | EfficientNet-B0 | 1.11 → 0.63 | 0.94 → 0.71 | 54 s | 31 s |

  - LensNet's validation loss spiked in epoch 2, at the peak learning rate (1e-3, right after the warm-up; specificity
    0.15). Selection on validation loss kept epoch 1, as intended. Check that the spike settles in the E19 histories.
  - EfficientNet starts high (train loss 2.9 in the smoke run): timm initialises the 2-class head uniformly in
    ±1/√2, which gives logits with std ≈ 3 at the start. It recovers within a few epochs: a 5-epoch run with 500 per
    class (`results/e18/efficientnet_5ep`) went from 1.73 to 0.51 train loss and ended at 0.60 validation loss. No
    change made.
  - DeepLens' second epoch was about 2× slower than its first, in the smoke run (85 → 165 s) and on the full set
    (341 → 732 s). That points to memory swapping or sustained-load throttling. Watch `sysctl vm.swapusage` during
    E19. If swap keeps growing, `--batch_size 32` for DeepLens would be a labelled change to the shared recipe.
  - Scoring the real set takes about 1 min per model.
  - **E19 estimate** (3 seeds × at most 50 epochs, steady-state epoch time): LensNet ≈ 50 min, EfficientNet ≈ 1.3 h,
    DeepLens ≈ 14–31 h (341–732 s per epoch), so about 16–33 h in total. That is an upper bound: early stopping
    (patience 10) should end most runs earlier.
- **Depends on:** C6, C9–C13
- **To do:** run each architecture locally on MPS for 2 epochs on a small PRISM subset (`--max_samples_per_class 100`).
  Check that the loss goes down, the outputs are written and `load_finetuned` reloads the model. Note the time per
  epoch on the full PRISM set, to estimate how long E19 takes on the laptop.

### E19. Final runs on the laptop
- **Status:** done except DeepLens seed 2 (2026-11-22/23, `results/e19/`). 8 of 9 runs finished; DeepLens seed 2 stopped
  after epoch 14 and was not resumed (`scripts/run_seeds.sh` resumes it). LensNet seeds 1 and 2 early-stopped after 16
  and 11 epochs (best epochs 6 and 1): the validation loss spiked at the peak learning rate and did not settle within
  the patience. Aggregate in `results/e19/aggregate/`.
- **Depends on:** E18, C16, D5
- **To do:** run 3 architectures × 3 seeds (D5) through `scripts/run_seeds.sh` on the laptop (`--gpu`, MPS), with the
  default data paths. Keep every `system_info.json` and the run directories intact under `results/`. Keep the laptop
  plugged in and awake for the whole run.
- **Command (from E18):** `caffeinate -is scripts/run_seeds.sh --models "lensnet efficientnet deeplens" --results
  results/e19 --real`, then `.venv/bin/python scripts/aggregate_runs.py results/e19`. The fast models go first.
  Use a separate `--results` directory, because the aggregator searches every subfolder: pointed at `results/`, it
  would also count the E18 runs and the older runs there.

### E20. Evaluate every run with frozen thresholds
- **Status:** done (`results/e19/*/seed_*/real_results.json`, `results/e19/aggregate/`). Real ROC-AUC is below 0.5 for
  every run (0.420–0.488). Thresholds used the max-F2 rule (D3 was still open). The paired-difference bootstrap of
  the thesis decision rule is not implemented yet. ROC figure: `scripts/plot_roc.py results/e19 <out>`.
- **Depends on:** E19, C8
- **To do:** evaluate each run on the synthetic test set (done by the training run) and on the real set (C8). Aggregate
  with C16. Report the threshold-free metrics (ROC-AUC, PR-AUC with the prevalence baseline) next to the thresholded
  ones.

### E21. Error analysis
- **Status:** in progress. `scripts/error_analysis.py results/e19 --output_dir results/e19_error_analysis` has run
  (708 gallery images, empty coding sheet, overlap table). The manual coding is still open. For the final MIRAGE
  runs, run it on the Roihu results with the default `--subset test_region` (errors of the held-out region only; on the
  E19 pilot that is region 0: 940 images, 48 lenses, 400 sampled images) and code that sheet.
- **Depends on:** E20, C17
- **To do:** code the sampled FP and FN with the C17 sheet. Optionally have the supervisor code a random 20 % blind and
  report agreement. Present the results as descriptive counts plus 2–4 example cutouts per major category.

---

## Writing (`../Master-thesis/sections/`)

### W22. Fill the `data.tex` TODOs
- **Status:** open
- **To do:** add the following (open TODOs are at about lines 109, 172, 213, 230–245):
  - PRISM composition: 2,000 lenses = 80 base systems × 25 variations; 2,000 non-lenses = 688 central, 698 pair, 614
    group
  - the grouping key `base_lens_id`
  - the split table: 1,400/300/300 lenses (56/12/12 systems) and 1,401/300/299 non-lenses at split seed 42
  - the real set: 277 lenses (78 confident + 199 calibration) and 4,754 non-lenses (2,608 look-alikes + 2,146
    hand-checked)
  - the cutout format: 300 × 300 px at 0.03″/px, MJy/sr

  Remove the outdated "~400 lenses / ~1,000 non-lenses" numbers.

### W23. Synthetic vs real statistics for the limitations section
- **Status:** open
- **To do:** recompute the per-band background (median) and noise (1.4826 × MAD) on the **full** PRISM and real sets.
  A spot check of 60 cutouts each found:
  - PRISM noise in F277W/F444W is about 2.5× the real value (0.023/0.025 vs 0.009/0.011)
  - PRISM backgrounds are 2–4× higher (0.0036–0.0066 vs about 0.0015 MJy/sr)

  Write a small script (`scripts/domain_stats.py`) that outputs a CSV and a LaTeX table, and ask the PRISM authors
  whether the offset is a sky pedestal.

### W24. Write `methodology.tex`
- **Status:** in progress (thesis branch `update/results-e19`): methodology TODOs filled from the final runs,
  `results.tex` written.
- **Depends on:** D1–D5 and the final code
- **To do:** turn the Claude Doc "Chapter 5 — Methods" (https://claude.ai/artifact/DhvJQrpNLMjFPxvQKbd9mA, sections
  5.1–5.9) into LaTeX. Take the hyperparameters and software versions from the final runs' `system_info.json`, not from
  the doc. Update the `literature.tex` baseline sentence according to D2.

### W25. Pilot and pretrained runs
- **Status:** open
- **To do:** keep the real-data pilot runs in `results/` (LensNet ROC-AUC 0.53, collapsed; DeepLens 0.56; TEGLIE 0.62;
  GraViT unfinished) out of the main results. Mention them at most as a pilot that motivates synthetic training (168
  real training lenses are not enough). Label any pretrained fine-tuning or GraViT run as a side experiment.

---

## Roihu phase (agreed with the supervisors, about 2026-11-27)

Goal: as many well-defined experiments as the remaining window allows (runs until about **2026-12-11**), then update
the thesis and submit. Every final number comes from Roihu. Items are in priority order: if time runs out, drop from the
bottom. Each experiment uses `scripts/run_seeds.sh` (or its Slurm array mode, R26) with its own `--results`
directory, so the aggregator never mixes experiments.

Time per run on a GH200 is not measured yet; the R26 smoke job measures it. On the laptop, DeepLens took 341–732 s
per epoch, LensNet about 20 s and EfficientNet-B0 about 31 s.

### R26. Set up Roihu (was O26)
- **Status:** in progress. Scripts merged (#22) and tested on the laptop (steps 5–8); step 2 partly checked on Roihu
  (2026-12-06, below); steps 1, 3, 4 and the smoke job are open. **Blocks everything below.**
  - Checked on Roihu (2026-12-06): `sinfo` lists `gpumedium` (36 h limit) and `gputest` (15 min); `module avail`
    shows `python-pytorch/2.10` and `/2.13` (default). `slurm/roihu_env.sh` now pins `python-pytorch/2.13`.
    `slurm/finetune.sh` follows CSC's single-GPU example (`--nodes=1`, `--gres=gpu:gh200:1`, 72 CPUs) and has no
    `--mem` line any more: on Roihu memory is fixed per GPU (212 GiB). Still to see: `timm` in the venv, the smoke job.
  - Done: `slurm/finetune.sh` rewritten as an array task that calls `scripts/run_seeds.sh` for one (model, seed)
    (shared recipe, `<RESULTS>/<model>/seed_<s>/`, resume, `--real` evaluation); `slurm/submit.sh` sizes `--array`
    for a models × seeds matrix; `slurm/roihu_env.sh` (module, venv, data paths); `slurm/setup_roihu.sh` (venv with
    `requirements-finetune.txt`, import and data checks, checksum comparison); `scripts/data_checksums.py` and the
    laptop list `datasets/data_checksums_laptop.csv` (9,034 files: 4,000 PRISM `.npy` + 2 catalogs, 5,031 real, the
    manifest); `scripts/sync_roihu.sh`; `datasets/sources.py` reads `LENSDET_PRISM_DIR`, `LENSDET_COSMOS_ROOT`,
    `LENSDET_REAL_LENS_DIR`; `system_info.json` records `device`, `mixed_precision_used`, `hostname`, `slurm_job_id`.
  - Tested on the laptop with a stand-in `module` command: a 1-epoch LensNet task through `slurm/finetune.sh` wrote
    every output plus `real_results.json`, read the data through the `LENSDET_*` variables, and a second call skipped
    it; the array mapping and the out-of-range check work; `submit.sh` dry run prints the right `sbatch` call.
  - Not checked (needs Roihu): the Roihu data, the epoch times, the time limit for E27.
- **Where it stands:** nothing has run on Roihu since the pilot. SSH from this laptop to Roihu is not set up yet (no
  `Host roihu` entry in `~/.ssh/config`, which `scripts/sync_roihu.sh` needs). A run cut off by the time limit has no
  `test_results.json` and trains again from the start, so `--time` must fit a whole run.
- **Still open on Roihu (2026-12-06), in this order** (commands in README "Running on Roihu"):
  1. A `Host roihu` entry in `~/.ssh/config` on the laptop (for `scripts/sync_roihu.sh`), and the project's GPU
     billing units for the window.
  2. `git clone` the repo to `/scratch/ituomine/COSMOS-WEB-LENS/LensDetection-git` (the README path).
  3. `slurm/setup_roihu.sh`: venv with `timm`, import and data checks, PRISM `.npz` arrays and the number of
     `tng_lens.halo_id` groups, the checksum comparison of the real data.
  4. Build MIRAGE: `source slurm/roihu_env.sh && python3 scripts/build_mirage_images.py --out "$LENSDET_MIRAGE_DIR"`,
     then note the counts per kind and per split here (Data table).
  5. Smoke job: the three architectures, 2 epochs, 100 per class, on MIRAGE (default) and once with
     `TRAIN_DATA=prism`; check `real_results.json` (with `held_out_region` for MIRAGE) and the aggregator.
  6. Timing: the epoch times from the smoke job (and one full-data epoch per architecture), noted here, set `--time`
     for E27 with margin.
- **Files:** `slurm/finetune.sh`, `slurm/submit.sh`, `slurm/roihu_env.sh`, `slurm/setup_roihu.sh`, `README.md`
- **To do:**
  1. Access: SSH key registered in MyCSC, a `Host roihu` entry in `~/.ssh/config`, project `ituomine` has GPU
     billing units for the window. Ask how many GPU hours the project has.
  2. ~~Check that `module load python-pytorch/<version>` exists on Roihu~~ (2.13, pinned); `slurm/setup_roihu.sh`
     adds `timm` etc. in a venv on top of it.
  3. Code on Roihu: a git clone of this repo under `/scratch/ituomine/COSMOS-WEB-LENS/LensDetection`, updated with
     `git pull` (no hand-copied files).
  4. Data: check that `ROIHU_PRISM_DIR` and `ROIHU_COSMOS_ROOT` hold the same files as the laptop copies (file count and
     a checksum list of PRISM `npy/`, same manifest, same `file_qc.json` result). Copy the COWLS real lenses
     (`--real_lens_dir`) if they are not there.
  5. Make `slurm/finetune.sh` follow the shared recipe: drop the overrides above, take `SEED`, `RESULTS` and extra
     arguments from the environment, write to `<results>/<model>/seed_<s>/` like `run_seeds.sh`, and run
     `pipelines.evaluate_real` after training. Time limit from the smoke job, with margin.
  6. Job array: index → (model, seed, configuration), skipping runs whose `test_results.json` exists (resumable, like
     `run_seeds.sh`). One GPU per task.
  7. Mixed precision is on by default on CUDA. Keep it (it is recorded in `system_info.json`) and say so in the thesis;
     every final run uses the same setting.
  8. Copy results back with `rsync` into `results/roihu/...`; keep the run directories intact.
- **Done when:** a 2-epoch smoke array job of all three architectures runs on Roihu, writes the standard outputs plus
  `real_results.json`, and `scripts/aggregate_runs.py` reads the copied-back directories. The epoch times are noted
  here.

### E27. Final matrices on Roihu: MIRAGE, plus a PRISM comparison
- **Status:** open. D3 is implemented (default recall ≥ 0.90, both thresholds stored), so nothing in the code blocks
  the submission once R26 is done; merge the D3 branch first, because the threshold is frozen in each checkpoint.
- **Depends on:** R26, D3 (implemented, pending supervisor confirmation), the MIRAGE build (R26 step 4)
- **To do:** two matrices, each LensNet, DeepLens, EfficientNet-B0 × **5 seeds** (D5's original default; the 3-seed
  limit was a laptop constraint), split seed 42, `--real`, each in its own results directory:
  1. MIRAGE (the default): `MODELS="lensnet deeplens efficientnet" SEEDS="0 1 2 3 4" slurm/submit.sh results/roihu/e27`
  2. PRISM comparison: `TRAIN_DATA=prism ... slurm/submit.sh results/roihu/e27_prism`

  Then aggregate each directory on its own (MIRAGE: `mirage_test`, `real_heldout`, `real_heldout_confident` are the
  external sets; PRISM: `prism_test`, `real`, `real_confident`, `real_calibration`), E20 evaluation and E21 error
  analysis on these runs (the laptop E19 runs become the pilot). D1 decides which matrix is the headline.
- **Done when:** 2 × 15 runs with `test_results.json` and `real_results.json`, aggregated.

### E28. Recipe sensitivity (labelled variants of the shared recipe)
- **Status:** open
- **Depends on:** E27
- **To do:** LensNet's validation loss spiked at the peak LR (1e-3) and two seeds stopped early; DeepLens slowed down on
  the laptop. Run labelled variants, 3 seeds each: LensNet at peak LR 3e-4; all three architectures with
  `--class_weighting balanced` (no effect on PRISM-only 1:1 data, so mainly a check for E29). Report them as
  sensitivity checks next to the main table, not as the main result.

### E29. Training-data configurations (PRISM only / real only / real + PRISM)
- **Status:** open
- **Depends on:** R26, R29
- **To do:** 3 configurations × 3 architectures × 5 seeds (the "27 runs" slide, now with 5 seeds). All scored on the
  same held-out real test images: sky region 0 (940 images, 48 lenses), which no configuration trains or validates on.
  Decide class weighting for the real-data configurations (5.5 % lenses) and, for real + PRISM, whether validation uses
  PRISM + real or real only. With MIRAGE as the default (D1), the natural set is `mirage` / `real` / `real+mirage`,
  all split by sky region and scored on `real_heldout`.

### R29. Configuration-aware real evaluation and aggregation
- **Status:** mostly done in #25. Left: steps 3 (for PRISM runs) and 4.
- **Depends on:** C8, C16
- **To do** (from the hidden "What is left to complete" slide):
  1. ~~`pipelines/evaluate_real.py`: score a run on the real test region only (`--real_subset test_region`), so a
     real-trained model is never scored on its own training images.~~ Done differently in #25: no option; for runs
     trained with MIRAGE or real data (`mirage`, `real`, `real+mirage`, `both`) `real_results.json` always gets a
     `held_out_region` block (the real images of the run's `--test_region`, with `external` false when real data
     was trained on).
  2. ~~`scripts/aggregate_runs.py`: a configuration column (`train_data`) and the set `real_test_region`.~~ Done in
     #25: `train_data` is recorded (`runs.csv`, `test_results.json`, `system_info.json`, `real_results.json`), the
     aggregator warns when one folder mixes configurations, and the sets are `real_heldout` and
     `real_heldout_confident`.
  3. PRISM runs get no `held_out_region` block (PRISM has no sky regions). To compare them with MIRAGE and real-data
     runs on the same images, re-score their region-0 real images from the saved `real_predictions.csv` (no
     retraining): either give PRISM runs a `held_out_region` block too, or a small script. Open.
  4. 2-epoch smoke tests of each model with `--train_data real`, `both` and `real+mirage` (the last on Roihu). Open.

### E30. Domain gap: matched noise and background
- **Status:** open
- **Depends on:** W23 (full-set statistics), E27
- **To do:** the PRISM-only models score real images at chance (ROC-AUC 0.42–0.49), and PRISM noise and backgrounds
  are 2–4× the real values. Test it: one PRISM-only variant whose inputs are brought to the real statistics (subtract
  the per-band sky median, and/or rescale noise to the real level), 3 architectures × 3 seeds. If real ROC-AUC moves
  clearly above 0.5, the domain gap is a supported explanation, not just a hypothesis.

### E31. More architectures and pretrained side experiments
- **Status:** open. Only if time remains, and only after the supervisors agree (the deck proposed fine-tuning as future
  work).
- **To do:** TEGLIE from scratch (4th architecture, 5 seeds). Side experiment, labelled as such: fine-tune the
  published DeepLens and TEGLIE weights (`PRETRAINED=1 INPUT_PRESET=native`) and GraViT on PRISM.

### E32. How much synthetic data is needed
- **Status:** open. Only if time remains.
- **To do:** learning curve: train on 25 %, 50 % and 100 % of the PRISM training base systems (grouped by
  `base_lens_id`, test set unchanged), 3 architectures × 3 seeds. Optional for E29: real + PRISM with a growing number of
  PRISM systems.

### W33. More figures for the thesis
- **Status:** open
- **To do** (scripts under `scripts/`, outputs as PDF into `../Master-thesis/figures/`):
  - example cutouts: PRISM lens / non-lens types, real lens / look-alike / hand-checked non-lens (Lupton RGB)
  - training and validation curves per architecture (mean ± sd over seeds, from `training_history.json`)
  - ROC and PR curves, synthetic vs real (`scripts/plot_roc.py`, add it to git)
  - P(lens) distributions per class on synthetic and real data
  - per-configuration comparison (E29) and per-variant comparison (E28, E30, E32)
  - domain statistics: per-band noise and background histograms, PRISM vs real (W23)
  - error-analysis examples: 2–4 cutouts per category (E21), Grad-CAM for a few of them (`scripts/gradcam.py`)

### W34. Update the thesis with the Roihu results
- **Status:** open
- **Depends on:** E27 and whichever of E28–E32 finished
- **To do:** replace the laptop E19 numbers in `methodology.tex` and `results.tex` with the Roihu runs (hyperparameters
  and versions from their `system_info.json`), add the new experiments and figures, describe the laptop runs at most
  as a pipeline pilot, then the discussion and conclusion.

### Timeline (the remaining window, as of 6 Dec)

The plan from 28 Nov slipped: by 6 Dec the code is ready (MIRAGE #25, D3), but nothing has run on Roihu yet.

| Dates | Work |
|---|---|
| 6 Dec | Merge D3; R26 steps 1–4 (SSH, clone, `setup_roihu.sh`, build MIRAGE); smoke job; confirm D1 and D3 with the supervisors |
| 7 Dec | Timing from the smoke job; submit E27 (MIRAGE matrix, then the PRISM comparison) |
| 7 – 10 Dec | While E27 runs: E28, then E29 / E30 if GPU hours allow; W23 statistics and W33 figure scripts on the laptop |
| 10 – 11 Dec | Last runs finish; copy back (`scripts/sync_roihu.sh`), aggregate, E21 error analysis on the Roihu runs |
| from 11 Dec | W33 figures, W34 writing, then submission |
