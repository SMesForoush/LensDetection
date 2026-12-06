"""External evaluation of a trained model on every real COSMOS-Web DR1 cutout (TODO C8).

    python -m pipelines.evaluate_real results/deeplens_prism --gpu
    python -m pipelines.evaluate_real results/deeplens_prism/best_model.pth   # data paths default to the laptop

The model, its input transform and its decision threshold are all frozen: they are read from the checkpoint
(pipelines/load.py). The threshold is the one the training run chose on its own validation set; there is
deliberately no option to set it, and this script reads no validation (or other PRISM) data. Every real image in
the manifest is scored, unsplit and unsubsampled (datasets.sources.all_real_samples).

Writes, next to the checkpoint unless --output_dir is given:
    real_predictions.csv   one row per real image, same columns as the training run's test_predictions.csv
    real_data_quality_report.json  the corrupted real files that were dropped (datasets/quality.py); its own name,
                           so the training run's data_quality_report.json in the same directory is kept
    real_results.json      metrics at the frozen threshold, plus the threshold-free ROC-AUC and PR-AUC:
        overall            all real images
        per_source         real_lens_confident, real_lens_calibration (recall), lookalike, real_nonlens (specificity, FPR)
        per_tier           confident lenses + all non-lenses, calibration lenses + all non-lenses
    Every block with both classes has `prevalence` (lens fraction) and `pr_auc_random` (= prevalence, the PR-AUC of a
    random classifier) next to its PR-AUC, and `ci95`: stratified bootstrap 95 % intervals for recall, specificity,
    FPR, precision, F1, ROC-AUC and PR-AUC (settings under the top-level `bootstrap` key).
        held_out_region    (models trained on MIRAGE or real data) the same blocks over the real images of the run's
                           --test_region only. MIRAGE hosts are real DR1 pool galaxies (some are look-alikes of this
                           set) taken from the training regions, so for a MIRAGE model only this block is a fully
                           external evaluation; `overall` also holds non-lenses whose pixels it trained on.
        threshold_alternatives     {rule name: threshold} of every threshold rule the training run computed on its
                           validation set (decision D3: recall >= 0.90 and max F2); older checkpoints have only the
                           applied one
        at_threshold_alternatives  per rule: compact metrics (recall, specificity, FPR, precision, F1, confusion
                           matrix) of overall, per_source, per_tier and held_out_region at that rule's threshold, so
                           both rules can be reported without retraining. The blocks above use the applied threshold.
    real_roc_curve.csv, real_pr_curve.csv  ROC and PR curve points over all real images (pipelines/common.py::save_curves)
"""
import argparse
import json
import logging
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from datasets.quality import dropped_counts, save_report  # noqa: E402
from datasets.sources import (MODE_DATA, REAL_SOURCES, add_real_data_arguments, all_real_samples,  # noqa: E402
                              uses_mirage, uses_real)
from pipelines.common import (BOOTSTRAP_SAMPLES, binary_metrics, bootstrap_ci, bootstrap_settings,  # noqa: E402
                              compact_metrics, format_ci, make_loader, predict, save_curves, save_predictions,
                              select_device)
from pipelines.load import (frozen_threshold, frozen_threshold_alternatives, load_from_checkpoint,  # noqa: E402
                            read_checkpoint)

LENS_SOURCES = ("real_lens_confident", "real_lens_calibration")
NONLENS_SOURCES = tuple(s for s in REAL_SOURCES if s not in LENS_SOURCES)
TIERS = {"confident": "real_lens_confident", "calibration": "real_lens_calibration"}


def parse_arguments(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("run", help="Run directory (uses its best_model.pth) or a checkpoint file")
    p.add_argument("--output_dir", help="Where to write real_predictions.csv and real_results.json "
                                        "(default: the checkpoint's directory)")
    add_real_data_arguments(p.add_argument_group("real data"))
    s = p.add_argument_group("system")
    s.add_argument("--batch_size", type=int, default=64)
    s.add_argument("--num_workers", type=int, default=8)
    s.add_argument("--prefetch_factor", type=int, default=4)
    s.add_argument("--gpu", action="store_true", help="Use a GPU: NVIDIA (CUDA) if present, else Apple Silicon (MPS)")
    return p.parse_args(argv)


def setup_logging(output_dir):
    logger = logging.getLogger("evaluate_real")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    fmt = logging.Formatter("%(asctime)s - %(levelname)s - %(message)s")
    for handler in (logging.FileHandler(Path(output_dir) / "evaluate_real.log"), logging.StreamHandler()):
        handler.setFormatter(fmt)
        logger.addHandler(handler)
    return logger


def resolve_checkpoint(run):
    path = Path(run)
    if path.is_dir():
        path = path / "best_model.pth"
    if not path.is_file():
        raise FileNotFoundError(f"{path} not found")
    return path


def with_baseline(y_true, y_score, threshold):
    """binary_metrics (which has FPR and prevalence) plus counts, the PR-AUC of a random classifier (= prevalence)
    and the stratified bootstrap 95 % intervals (`ci95`)."""
    m = binary_metrics(y_true, y_score, threshold)
    return {**m, "n": int(len(y_true)), "lenses": int(np.sum(y_true)), "pr_auc_random": m["prevalence"],
            "ci95": bootstrap_ci(y_true, y_score, threshold)}


def source_metrics(y_true, y_score, threshold):
    """One-class metrics for a single source: recall for lens sources, specificity and FPR for non-lens sources."""
    y_pred = y_score >= threshold
    out = {"n": int(len(y_true)), "label": int(y_true[0]) if len(y_true) else None,
           "mean_lens_probability": float(np.mean(y_score)) if len(y_score) else None,
           "median_lens_probability": float(np.median(y_score)) if len(y_score) else None}
    if out["label"] == 1:
        tp = int(np.sum(y_pred))
        out.update(TP=tp, FN=out["n"] - tp, recall=tp / out["n"])
    elif out["label"] == 0:
        fp = int(np.sum(y_pred))
        out.update(TN=out["n"] - fp, FP=fp, specificity=1 - fp / out["n"], fpr=fp / out["n"])
    return out


def real_metrics(y_true, y_score, sources, threshold):
    sources = np.asarray(sources)
    if set(sources) - set(REAL_SOURCES):
        raise ValueError(f"Unexpected sources {sorted(set(sources) - set(REAL_SOURCES))}")
    nonlens = np.isin(sources, NONLENS_SOURCES)
    results = {
        "overall": with_baseline(y_true, y_score, threshold),
        "per_source": {s: source_metrics(y_true[sources == s], y_score[sources == s], threshold)
                       for s in REAL_SOURCES},
        "per_tier": {},
    }
    for tier, lens_source in TIERS.items():
        keep = nonlens | (sources == lens_source)
        results["per_tier"][tier] = {"sources": [lens_source, *NONLENS_SOURCES],
                                     **with_baseline(y_true[keep], y_score[keep], threshold)}
    return results


def compact_real_metrics(y_true, y_score, sources, threshold):
    """real_metrics at another threshold, without the bootstrap and the threshold-free metrics (for the alternatives)."""
    sources = np.asarray(sources)
    nonlens = np.isin(sources, NONLENS_SOURCES)
    per_source = {}
    for s in REAL_SOURCES:
        m = source_metrics(y_true[sources == s], y_score[sources == s], threshold)
        per_source[s] = {k: v for k, v in m.items() if "probability" not in k}
    return {"overall": compact_metrics(y_true, y_score, threshold),
            "per_source": per_source,
            "per_tier": {tier: compact_metrics(y_true[nonlens | (sources == s)], y_score[nonlens | (sources == s)],
                                               threshold)
                         for tier, s in TIERS.items()}}


def log_compact(logger, label, m):
    logger.info(f"  {label}: recall {m['recall']:.4f}, specificity {m['specificity']:.4f}, FPR {m['fpr']:.4f}, "
                f"precision {m['precision']:.4f}, F1 {m['f1']:.4f}")


def main(argv=None):
    args = parse_arguments(argv)
    ckpt_path = resolve_checkpoint(args.run)
    output_dir = Path(args.output_dir) if args.output_dir else ckpt_path.parent
    output_dir.mkdir(parents=True, exist_ok=True)
    logger = setup_logging(output_dir)

    ckpt = read_checkpoint(ckpt_path)
    threshold, rule, threshold_from = frozen_threshold(ckpt, ckpt_path)
    alternatives = frozen_threshold_alternatives(ckpt, threshold, rule)
    model, transform = load_from_checkpoint(ckpt)
    train_args = ckpt.get("args", {})
    # Runs from before --train_data existed trained on real data (the old default) unless they had no real data at all.
    train_data = train_args.get("train_data") or ("both" if train_args.get("include_prism") else "real")
    logger.info(f"Checkpoint {ckpt_path}: model '{ckpt['model_name']}', epoch {ckpt.get('epoch')}, "
                f"trained with --train_data {train_data}")
    logger.info(f"Frozen threshold {threshold:.4f} ({rule}), read from {threshold_from}")
    others = {name: t for name, t in alternatives.items() if name != rule}
    if others:
        logger.info("Also reported at the other validation thresholds: " +
                    ", ".join(f"{t:.4f} ({name})" for name, t in others.items()))
    logger.info(f"Input transform: {transform.config()}")
    if train_data not in MODE_DATA:
        raise ValueError(f"Unknown --train_data '{train_data}' in the checkpoint")
    test_region = train_args.get("test_region", 0)
    region_split = uses_real(train_data) or uses_mirage(train_data)
    if uses_real(train_data):
        logger.warning(f"This model was trained with --train_data {train_data}: real images were in its training, "
                       f"validation and test splits, so this is NOT an external evaluation (held_out_region = its "
                       f"real test region {test_region})")
    elif uses_mirage(train_data):
        logger.warning(f"This model was trained on MIRAGE, whose hosts are real pool galaxies of the training regions: "
                       f"only `held_out_region` (the real images of test region {test_region}) is fully external")

    samples, quality_report = all_real_samples(args, logger)  # corrupted files dropped (datasets/quality.py)
    logger.info(f"Data quality report saved to {save_report(quality_report, output_dir, "real_data_quality_report.json")}")
    paths = [s.path for s in samples]
    labels = [s.label for s in samples]
    sources = [s.source for s in samples]

    device = select_device(args.gpu, logger)
    model = model.to(device)
    loader = make_loader(paths, labels, transform, args, shuffle=False)
    loss, y_true, y_score = predict(model, loader, nn.CrossEntropyLoss(), device, use_amp=device.type == "cuda")
    if len(y_true) != len(samples) or not np.array_equal(y_true, np.asarray(labels)):
        raise RuntimeError(f"Scored {len(y_true)} of {len(samples)} real images, or out of order")

    results = {
        "checkpoint": str(ckpt_path), "model_name": ckpt["model_name"], "epoch": ckpt.get("epoch"),
        "train_data": train_data, "split_seed": train_args.get("split_seed"), "seed": train_args.get("seed"),
        "external_evaluation": train_data == "prism",  # for MIRAGE: held_out_region only
        "threshold": threshold, "threshold_rule": rule, "threshold_read_from": threshold_from,
        "threshold_alternatives": alternatives,
        "transform": transform.config(), "real_manifest": str(args.real_manifest),
        "counts": {"n": len(samples), "lenses": int(sum(labels)), "nonlenses": len(labels) - int(sum(labels)),
                   "sources": {s: sources.count(s) for s in REAL_SOURCES},
                   "dropped_corrupted": dropped_counts(quality_report)},
        "loss": loss,
        "bootstrap": bootstrap_settings(),
        **real_metrics(y_true, y_score, sources, threshold),
    }
    if region_split:
        held = np.array([s.region == test_region for s in samples])
        held_sources = np.asarray(sources)[held]
        results["held_out_region"] = {
            "region": test_region, "external": not uses_real(train_data),
            "counts": {"n": int(held.sum()), "lenses": int(y_true[held].sum()),
                       "sources": {s: int(np.sum(held_sources == s)) for s in REAL_SOURCES}},
            **real_metrics(y_true[held], y_score[held], held_sources, threshold)}
    results["at_threshold_alternatives"] = {}
    for name, t in alternatives.items():
        block = {"threshold": t, **compact_real_metrics(y_true, y_score, sources, t)}
        if region_split:
            block["held_out_region"] = compact_real_metrics(y_true[held], y_score[held], held_sources, t)
        results["at_threshold_alternatives"][name] = block
    with open(output_dir / "real_results.json", "w") as f:
        json.dump(results, f, indent=2)
    save_predictions(output_dir / "real_predictions.csv", paths, sources, y_true, y_score, threshold)
    save_curves(output_dir, y_true, y_score, prefix="real_")

    o = results["overall"]
    logger.info("=" * 80)
    logger.info(f"REAL DATA ({o['n']} images, {o['lenses']} lenses, prevalence {o['prevalence']:.4f}), "
                f"threshold {threshold:.4f} [95 % stratified bootstrap interval, {BOOTSTRAP_SAMPLES} resamples]")
    for key in ("recall", "specificity", "fpr", "precision", "f1", "roc_auc", "pr_auc", "pr_auc_random"):
        logger.info(f"  {key:14s}: {o[key]:.4f}{format_ci(o['ci95'], key)}")
    logger.info(f"  confusion     : {o['confusion_matrix']}")
    for source, m in results["per_source"].items():
        if not m["n"]:
            logger.warning(f"  {source}: no images in the manifest")
            continue
        key = "recall" if m["label"] == 1 else "fpr"
        logger.info(f"  {source:22s}: {m['n']:5d} images, {key} {m[key]:.4f}")
    for tier, m in results["per_tier"].items():
        logger.info(f"  tier {tier:11s}: recall {m['recall']:.4f}, precision {m['precision']:.4f}, "
                    f"ROC-AUC {m['roc_auc']:.4f}, PR-AUC {m['pr_auc']:.4f} (random {m['pr_auc_random']:.4f})")
    if "held_out_region" in results:
        h = results["held_out_region"]
        o = h["overall"]
        logger.info(f"HELD-OUT REGION {h['region']} ({o['n']} images, {o['lenses']} lenses"
                    f"{', external' if h['external'] else ', the real test split'}):")
        for key in ("recall", "specificity", "fpr", "precision", "roc_auc", "pr_auc", "pr_auc_random"):
            logger.info(f"  {key:14s}: {o[key]:.4f}{format_ci(o['ci95'], key)}")
    for name, a in results["at_threshold_alternatives"].items():
        if name == rule:
            continue
        logger.info(f"AT THE {name} THRESHOLD {a['threshold']:.4f} (not the applied one):")
        log_compact(logger, "all real images", a["overall"])
        if "held_out_region" in a:
            log_compact(logger, "held-out region", a["held_out_region"]["overall"])
    logger.info("=" * 80)
    logger.info(f"Wrote {output_dir / 'real_results.json'}, {output_dir / 'real_predictions.csv'} and the "
                f"real_roc_curve.csv / real_pr_curve.csv curve points")
    return results


if __name__ == "__main__":
    main()
