#!/usr/bin/env python3
"""Paired-difference bootstrap between architectures on the same images: the decision rule of the thesis (TODO E20).

    python scripts/compare_models.py results/roihu/e27 --output_dir results/roihu/e27/compare
    python scripts/compare_models.py results/roihu/e27 --subset test_region --output_dir ... --name compare_heldout
    python scripts/compare_models.py results/roihu/e27 --predictions test --output_dir ... --name compare_synthetic

The rule (methodology.tex, sections "Seeds and repetitions" and "Uncertainty from the finite test sets"; results.tex,
"Comparison of the architectures"), stated in advance: architecture A is called better than B on a metric only if
    (1) the seed means differ by more than two pooled standard deviations, |mean_A - mean_B| > 2 s_pooled, with
        s_pooled = sqrt((s_A^2 + s_B^2) / 2) of the per-seed values (sample sd, ddof = 1; the formula that gives the
        numbers in results.tex; --pooled_sd df weights by degrees of freedom instead), and
    (2) the 95 % bootstrap interval of the paired difference excludes zero.

Bootstrap (2): as pipelines/common.py::bootstrap_ci, 2,000 resamples (--n_boot) with seed 0 (--boot_seed), stratified
(lenses and non-lenses resampled separately, so the lens fraction is fixed), percentile interval. The images are
resampled ONCE per replicate and the same resample is applied to every run of every architecture (paired). With the
default --seed_mode mean, each replicate computes the metric for every seed's run (at that run's own frozen
threshold, for recall and FPR) and averages over the seeds of each architecture, so the interval is that of the
difference of the seed means, the quantity condition (1) compares; it reflects the finite test set, not seed-to-seed
variation (that is condition (1)). --seed_mode median uses one run per architecture, the median-ROC-AUC seed of
scripts/error_analysis.py; condition (1) is then not applicable.

Images: --predictions real (default, real_predictions.csv) or test (test_predictions.csv, each run's own test split;
the same images for every run trained with one --train_data and --split_seed). Only images scored by every compared
run are used (the log says how many were left out). --subset test_region keeps the real images of each run's
--test_region (pipelines/evaluate_real.py's held_out_region; needed for models trained on real images or MIRAGE),
region<N> a given region; real_predictions.csv rows are matched to sky regions by file name through the real
manifest (--real_manifest) when the CSV has no region column. --tier confident|calibration keeps that lens tier and
all non-lenses.

Metrics (--metrics): roc_auc, pr_auc (average precision, as everywhere in the pipeline), recall and fpr at each run's
frozen threshold. "Better" means higher, except FPR (lower).

Writes to --output_dir:
    <name>.csv        per pair x metric: seeds, seed means and sds, difference (A - B), 2 s_pooled, condition (1),
                      bootstrap interval, condition (2), decision
    <name>_runs.csv   per run: its metrics on the common images (check against real_results.json for --subset all)
    <name>.tex        booktabs tabular: comparison, metric, difference, 2 s_pooled, 95 % interval, decision
"""
import argparse
import itertools
import logging
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import thesis_plots as tp  # noqa: E402

logger = logging.getLogger("compare_models")
METRICS = ("roc_auc", "pr_auc", "recall", "fpr")
METRIC_LABELS = {"roc_auc": "ROC-AUC", "pr_auc": "PR-AUC", "recall": "Recall", "fpr": "FPR"}
LOWER_IS_BETTER = {"fpr"}


def parse_arguments(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("results", help="Results folder (searched for run directories)")
    p.add_argument("--models", nargs="+", help="Only these architectures")
    p.add_argument("--pairs", nargs="+", help="Pairs to compare as A:B (default: every pair, in model order)")
    p.add_argument("--predictions", choices=["real", "test"], default="real")
    p.add_argument("--subset", default="all", help="all, test_region or region<N> (real predictions only)")
    p.add_argument("--tier", choices=["all", "confident", "calibration"], default="all")
    p.add_argument("--real_manifest", help="Real manifest (default: datasets/cosmos_real_manifest.csv)")
    p.add_argument("--seed_mode", choices=["mean", "median"], default="mean")
    p.add_argument("--metrics", nargs="+", choices=METRICS, default=list(METRICS))
    p.add_argument("--n_boot", type=int, default=2000)
    p.add_argument("--boot_seed", type=int, default=0)
    p.add_argument("--pooled_sd", choices=["equal", "df"], default="equal")
    p.add_argument("--decimals", type=int, default=3)
    p.add_argument("--output_dir", required=True)
    p.add_argument("--name", default="compare_models")
    return p.parse_args(argv)


# --------------------------------------------------------------------------------------
# Weighted metrics: a bootstrap resample = integer weights (how often each image was drawn)
# --------------------------------------------------------------------------------------
class RunScores:
    """One run's scores, sorted once, so that ROC-AUC and average precision of any resample (given as a matrix of
    weights, one row per replicate) are computed with cumulative sums. Matches sklearn's roc_auc_score and
    average_precision_score with sample_weight (ties handled the same way)."""

    def __init__(self, y, s, threshold):
        order = np.argsort(-s, kind="mergesort")
        self.order, self.y_sorted, self.s_sorted = order, y[order].astype(np.float32), s[order]
        self.starts = np.r_[0, np.flatnonzero(np.diff(self.s_sorted)) + 1]  # first index of each group of ties
        self.tp_mask = self.fp_mask = None
        if threshold is not None and math.isfinite(threshold):
            pred = s >= threshold
            self.tp_mask, self.fp_mask = pred & (y == 1), pred & (y == 0)

    def metrics(self, W):
        """{metric: array over the rows of W (replicates x images, in the original image order)}."""
        Ws = W[:, self.order].astype(np.float64)
        TPg = np.add.reduceat(Ws * self.y_sorted, self.starts, axis=1)  # lens weight per tie group, high to low
        FPg = np.add.reduceat(Ws * (1 - self.y_sorted), self.starts, axis=1)
        TP, FP = np.cumsum(TPg, axis=1), np.cumsum(FPg, axis=1)
        P, N = TP[:, -1], FP[:, -1]
        with np.errstate(invalid="ignore", divide="ignore"):
            # ROC-AUC: P(score of a lens > score of a non-lens) + 0.5 P(tie)
            auc = np.sum(FPg * (TP - TPg) + 0.5 * FPg * TPg, axis=1) / (P * N)
            # average precision: sum over thresholds of (recall step) x precision
            precision = np.where(TP + FP > 0, TP / (TP + FP), 0.0)
            ap = np.sum(TPg * precision, axis=1) / P
            out = {"roc_auc": auc, "pr_auc": ap}
            if self.tp_mask is not None:
                out["recall"] = W[:, self.tp_mask].sum(axis=1, dtype=np.float64) / P
                out["fpr"] = W[:, self.fp_mask].sum(axis=1, dtype=np.float64) / N
        return out


def bootstrap_weights(y, n_boot, seed):
    """(n_boot x n) matrix of draw counts: lenses and non-lenses resampled separately, each to its own count."""
    rng = np.random.default_rng(seed)
    pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    W = np.zeros((n_boot, len(y)), dtype=np.float32)
    for b in range(n_boot):
        idx = np.r_[rng.choice(pos, len(pos)), rng.choice(neg, len(neg))]
        W[b] = np.bincount(idx, minlength=len(y))
    return W


# --------------------------------------------------------------------------------------
def load_scores(runs, args, manifest):
    """Aligned (y, {run_dir: scores}, image names) over the images every run scored."""
    filename = f"{args.predictions}_predictions.csv"
    frames = {}
    for r in runs.itertuples():
        f = Path(r.run_dir) / filename
        if not f.is_file():
            logger.warning(f"{r.run_dir}: no {filename}; run left out")
            continue
        P = tp.read_predictions(r.run_dir, filename, manifest if args.predictions == "real" else None)
        if args.predictions == "real":
            P = tp.tier_filter(tp.subset_real(P, args.subset, r.test_region), args.tier)
        elif args.subset != "all" or args.tier != "all":
            raise ValueError("--subset and --tier apply to --predictions real only")
        if P["name"].duplicated().any():
            raise ValueError(f"{f}: an image is scored twice")
        frames[r.run_dir] = P.set_index("name")
    if not frames:
        raise FileNotFoundError(f"No {filename} in the runs")
    common = sorted(set.intersection(*(set(P.index) for P in frames.values())))
    for run, P in frames.items():
        if len(P) > len(common):
            logger.warning(f"{run}: {len(P) - len(common)} of its {len(P)} images are not scored by every run; "
                           f"left out")
    labels = pd.concat({k: P.loc[common, "true_label"] for k, P in frames.items()}, axis=1)
    if (labels.nunique(axis=1) > 1).any():
        raise ValueError("The runs disagree on the true label of some images")
    y = labels.iloc[:, 0].to_numpy(dtype=int)
    scores = {k: P.loc[common, "lens_probability"].to_numpy(dtype=float) for k, P in frames.items()}
    return y, scores, common


def main(argv=None):
    logging.basicConfig(level=logging.INFO, format="%(levelname)s - %(message)s")
    args = parse_arguments(argv)
    runs = tp.collect_runs(args.results, args.models)
    runs = runs[runs[f"has_{args.predictions}_predictions"]]
    if runs.empty:
        logger.error(f"No runs with {args.predictions}_predictions.csv under {args.results}")
        return 1
    if args.seed_mode == "median":
        runs = pd.DataFrame([tp.median_seed_run(g) for _, g in runs.groupby("model", sort=False)])
    if runs["test_region"].nunique() > 1 and args.subset == "test_region":
        logger.warning(f"The runs have different test regions {sorted(runs['test_region'].unique())}: the common "
                       f"image set may be small or empty")
    if args.predictions == "real":
        tp.warn_if_not_external(runs, args.subset)
    if runs["train_data"].nunique() > 1:
        logger.warning(f"The runs were trained on different data {sorted(runs['train_data'].dropna().unique())}")
    manifest = tp.read_manifest(args.real_manifest) if args.predictions == "real" else None
    y, scores, names = load_scores(runs, args, manifest)
    runs = runs[runs["run_dir"].isin(scores)].reset_index(drop=True)
    models = sorted(runs["model"].unique(), key=tp.model_sort_key)
    logger.info(f"{len(y)} images ({int(y.sum())} lenses) scored by all {len(runs)} runs of {', '.join(models)}")
    if y.sum() == 0 or y.sum() == len(y):
        logger.error("The common image set has a single class")
        return 1

    # point values per run, then the bootstrap (one weight matrix, applied to every run)
    W_full = np.ones((1, len(y)), dtype=np.float32)
    W = bootstrap_weights(y, args.n_boot, args.boot_seed)
    point, boot = {}, {}
    for r in runs.itertuples():
        rs = RunScores(y, scores[r.run_dir], r.threshold)
        point[r.run_dir] = {m: float(v[0]) for m, v in rs.metrics(W_full).items()}
        boot[r.run_dir] = rs.metrics(W)
    per_run = runs[["model", "seed", "threshold", "run_dir"]].copy()
    for m in args.metrics:
        per_run[m] = per_run["run_dir"].map(lambda d: point[d].get(m, math.nan))
    per_run["n_images"], per_run["n_lenses"] = len(y), int(y.sum())

    pairs = [tuple(p.split(":")) for p in args.pairs] if args.pairs else list(itertools.combinations(models, 2))
    rows = []
    for a, b in pairs:
        if a not in models or b not in models:
            logger.warning(f"pair {a}:{b}: model not found; skipped")
            continue
        ra, rb = runs[runs["model"] == a], runs[runs["model"] == b]
        for m in args.metrics:
            va = np.array([point[d][m] for d in ra["run_dir"]])
            vb = np.array([point[d][m] for d in rb["run_dir"]])
            ba = np.mean([boot[d][m] for d in ra["run_dir"]], axis=0)
            bb = np.mean([boot[d][m] for d in rb["run_dir"]], axis=0)
            d_boot = ba - bb
            d_boot = d_boot[np.isfinite(d_boot)]
            lo, hi = np.percentile(d_boot, [2.5, 97.5]) if d_boot.size else (math.nan, math.nan)
            sa = va.std(ddof=1) if len(va) > 1 else math.nan
            sb = vb.std(ddof=1) if len(vb) > 1 else math.nan
            if args.pooled_sd == "equal":
                s_pooled = math.sqrt((sa ** 2 + sb ** 2) / 2)
            else:
                s_pooled = math.sqrt(((len(va) - 1) * sa ** 2 + (len(vb) - 1) * sb ** 2) / (len(va) + len(vb) - 2)) \
                    if len(va) + len(vb) > 2 else math.nan
            diff = va.mean() - vb.mean()
            cond1 = bool(abs(diff) > 2 * s_pooled) if math.isfinite(s_pooled) else None
            cond2 = bool(lo > 0 or hi < 0) if math.isfinite(lo) else None
            winner_if = a if (diff > 0) != (m in LOWER_IS_BETTER) else b
            needed = [c for c in (cond1, cond2) if c is not None] if args.seed_mode == "median" else [cond1, cond2]
            decision = f"{winner_if} better" if needed and all(c is True for c in needed) else "no difference"
            if args.seed_mode == "median" and decision != "no difference":
                decision += " (interval only)"
            rows.append({"model_a": a, "model_b": b, "metric": m, "seeds_a": " ".join(map(str, ra["seed"])),
                         "seeds_b": " ".join(map(str, rb["seed"])), "mean_a": va.mean(), "sd_a": sa,
                         "mean_b": vb.mean(), "sd_b": sb, "diff": diff, "two_s_pooled": 2 * s_pooled,
                         "cond1_seed_means": cond1, "ci_low": lo, "ci_high": hi, "cond2_ci_excludes_0": cond2,
                         "decision": decision, "n_images": len(y), "n_lenses": int(y.sum()),
                         "predictions": args.predictions, "subset": args.subset, "tier": args.tier,
                         "seed_mode": args.seed_mode, "n_boot": args.n_boot})
    table = pd.DataFrame(rows)
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    table.to_csv(out / f"{args.name}.csv", index=False)
    per_run.to_csv(out / f"{args.name}_runs.csv", index=False)
    (out / f"{args.name}.tex").write_text(tex_table(table, args, len(y), int(y.sum())))
    with pd.option_context("display.width", 200, "display.max_columns", 30):
        print(per_run.drop(columns="run_dir").to_string(index=False, float_format=lambda v: f"{v:.4f}"))
        print()
        print(table[["model_a", "model_b", "metric", "mean_a", "mean_b", "diff", "two_s_pooled", "ci_low", "ci_high",
                     "decision"]].to_string(index=False, float_format=lambda v: f"{v:+.4f}"))
    logger.info(f"Wrote {args.name}.csv, {args.name}_runs.csv and {args.name}.tex to {out}")
    return 0


def tex_table(table, args, n, n_lens):
    d = args.decimals
    what = {"real": "real COSMOS-Web images", "test": "each run's own test split"}[args.predictions]
    lines = [f"% Paired-difference bootstrap (scripts/compare_models.py): {what}, subset {args.subset}, tier "
             f"{args.tier}; {n} images ({n_lens} lenses); {args.n_boot} stratified resamples; seed mode "
             f"{args.seed_mode}",
             "% Difference = seed mean of A - seed mean of B. Decision: both conditions of the rule hold."
             + (" $^*$: one run per architecture, so only the interval condition." if args.seed_mode == "median"
                else ""),
             "\\begin{tabular}{llcccl}", "\\toprule",
             "Comparison & Metric & Difference & $2s_\\mathrm{pooled}$ & 95\\,\\% interval & Decision \\\\",
             "\\midrule"]
    for k, ((a, b), g) in enumerate(table.groupby(["model_a", "model_b"], sort=False)):
        if k:
            lines.append("\\addlinespace")
        for i, r in enumerate(g.itertuples()):
            comp = f"{tp.model_label(a)} -- {tp.model_label(b)}" if i == 0 else ""
            sp = f"{r.two_s_pooled:.{d}f}" if math.isfinite(r.two_s_pooled) else "--"
            ci = f"[{r.ci_low:+.{d}f}, {r.ci_high:+.{d}f}]" if math.isfinite(r.ci_low) else "--"
            dec = "--" if r.decision == "no difference" else \
                tp.model_label(r.decision.split(" better")[0]) + ("$^*$" if "interval only" in r.decision else "")
            lines.append(f"{tp.tex_escape(comp)} & {METRIC_LABELS[r.metric]} & ${r.diff:+.{d}f}$ & {sp} & ${ci}$ & "
                         f"{tp.tex_escape(dec)} \\\\")
    lines += ["\\bottomrule", "\\end{tabular}", ""]
    return "\n".join(lines)


if __name__ == "__main__":
    sys.exit(main())
