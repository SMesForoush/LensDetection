#!/usr/bin/env python3
"""Compare experiments / training configurations: mean +- sd over seeds per architecture (TODO W33, E29).

    python scripts/plot_configurations.py MIRAGE=results/roihu/e27 PRISM=results/roihu/e27_prism \
        Real=results/roihu/e29_real "Real + MIRAGE=results/roihu/e29_real_mirage" --output_dir ../Master-thesis/figures
    python scripts/plot_configurations.py results/roihu/e27 results/roihu/e27_prism --labels MIRAGE PRISM \
        --set prism_test --metrics roc_auc pr_auc recall --output_dir ... --name configs_synthetic

Input: one results folder per configuration (the <results>/<model>/seed_<s>/ layout), labelled by --labels, by
LABEL=folder, or else by the training data recorded in the runs. Output: one panel per metric (--metrics, default
ROC-AUC and PR-AUC); per configuration one point per architecture at the mean over seeds, with an error bar of +- one
sample sd (ddof = 1; none for a single seed) and the individual seeds as small open markers. ROC-AUC has the chance
line at 0.5; PR-AUC has the PR-AUC of a random classifier (= the lens fraction of the set) as a short dashed line per
configuration, since the image set can differ between configurations.

Evaluation set (--set, default real_test_region): the real images of each run's --test_region (sky region 0 by
default), the only real images that are external for every configuration (MIRAGE hosts and real training images come
from the other regions), so all configurations are compared on the same images. Values are taken, per run, from
scripts/aggregate_runs.py (imported; its sets mirage_test, prism_test, real, real_confident, real_calibration,
real_heldout, real_heldout_confident and any it adds), falling back to its <folder>/aggregate/metrics_long.csv if the
import fails. A real set that a run's aggregate lacks (e.g. real_test_region / real_heldout for runs trained on PRISM,
whose real_results.json has no held_out_region) is computed here from the run's real_predictions.csv with the same
definitions (sklearn ROC-AUC and average precision; region from the real manifest): real, real_confident,
real_calibration, real_test_region (= real_heldout), real_test_region_confident (= real_heldout_confident). The
per-run CSV says where every value came from.

Writes to --output_dir: <name>.pdf (+ .png with --png), <name>_runs.csv (configuration, model, seed, metric, value,
source) and <name>_summary.csv (configuration, model, metric, n_seeds, mean, sd, baseline).
"""
import argparse
import logging
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import thesis_plots as tp  # noqa: E402  (sets the Agg backend)
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

logger = logging.getLogger("plot_configurations")
METRIC_LABELS = {"roc_auc": "ROC-AUC", "pr_auc": "PR-AUC", "recall": "Recall", "specificity": "Specificity",
                 "fpr": "FPR", "precision": "Precision", "f1": "F$_1$", "f2": "F$_2$"}
# sets computed from real_predictions.csv: (sky-region subset, lens tier)
COMPUTED_SETS = {"real": ("all", "all"), "real_confident": ("all", "confident"),
                 "real_calibration": ("all", "calibration"), "real_test_region": ("test_region", "all"),
                 "real_heldout": ("test_region", "all"), "real_test_region_confident": ("test_region", "confident"),
                 "real_heldout_confident": ("test_region", "confident")}
ALIASES = {"real_test_region": "real_heldout", "real_heldout": "real_test_region",
           "real_test_region_confident": "real_heldout_confident",
           "real_heldout_confident": "real_test_region_confident"}
SET_TITLES = {"real_test_region": "Real images of the held-out test region",
              "real_heldout": "Real images of the held-out test region", "real": "All real images",
              "prism_test": "PRISM test split", "mirage_test": "MIRAGE test region"}


def parse_arguments(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("results", nargs="+", help="One results folder per configuration (or LABEL=folder)")
    p.add_argument("--labels", nargs="+", help="One label per results folder")
    p.add_argument("--set", default="real_test_region", help="Evaluation set (see above)")
    p.add_argument("--metrics", nargs="+", default=["roc_auc", "pr_auc"], choices=list(METRIC_LABELS))
    p.add_argument("--models", nargs="+", help="Only these architectures")
    p.add_argument("--real_manifest", help="Real manifest (default: datasets/cosmos_real_manifest.csv)")
    p.add_argument("--no_aggregate", action="store_true",
                   help="Compute real sets from the predictions even when aggregate_runs.py has them")
    tp.add_output_arguments(p, "configurations")
    return p.parse_args(argv)


def aggregate_long(folder):
    """metrics_long (model, seed, set, metric, value) of a results folder via scripts/aggregate_runs.py."""
    try:
        import aggregate_runs as ag
        run_dirs = [d for d in ag.find_run_dirs([folder]) if "aggregate" not in d.parts]
        _, long = ag.collect(run_dirs)
        return long
    except Exception as e:  # noqa: BLE001 - its interface may change; fall back to its written output
        f = Path(folder) / "aggregate" / "metrics_long.csv"
        if f.is_file():
            logger.warning(f"aggregate_runs.collect failed ({type(e).__name__}: {e}); reading {f}")
            return pd.read_csv(f)
        logger.warning(f"aggregate_runs.collect failed ({type(e).__name__}: {e}) and no {f}")
        return pd.DataFrame(columns=["model", "seed", "set", "metric", "value"])


def computed_values(run, set_name, metrics, manifest):
    """{metric: value} of one run on a real set, from its real_predictions.csv."""
    if not run["has_real_predictions"]:
        return {}
    subset, tier = COMPUTED_SETS[set_name]
    P = tp.read_predictions(run["run_dir"], "real_predictions.csv", manifest)
    P = tp.tier_filter(tp.subset_real(P, subset, run["test_region"]), tier)
    if P.empty:
        return {}
    m = tp.binary_metrics(P["true_label"], P["lens_probability"], run["threshold"])
    m["pr_auc_random"] = m["prevalence"]
    return {k: m[k] for k in (*metrics, "pr_auc_random") if k in m}


def collect_values(label, folder, args, manifest):
    runs = tp.collect_runs(folder, args.models)
    long = pd.DataFrame() if args.no_aggregate else aggregate_long(folder)
    wanted = {args.set, ALIASES.get(args.set, args.set)}
    rows = []
    for run in runs.to_dict("records"):
        got, source = {}, None
        if not long.empty:
            sel = long[(long["model"] == run["model"]) & (long["seed"] == run["seed"]) & long["set"].isin(wanted)]
            got = dict(zip(sel["metric"], sel["value"]))
            source = "aggregate_runs"
        if not any(m in got for m in args.metrics) and args.set in COMPUTED_SETS:
            got, source = computed_values(run, args.set, args.metrics, manifest), "real_predictions.csv"
        if not any(m in got for m in args.metrics):
            logger.warning(f"{label}: {run['model']} seed {run['seed']} has no {args.set} values; skipped")
            continue
        for metric, value in got.items():
            if metric in (*args.metrics, "pr_auc_random") and value is not None and math.isfinite(value):
                rows.append({"configuration": label, "folder": folder, "model": run["model"], "seed": run["seed"],
                             "train_data": run["train_data"], "metric": metric, "value": float(value),
                             "source": source})
    return pd.DataFrame(rows)


def main(argv=None):
    logging.basicConfig(level=logging.INFO, format="%(levelname)s - %(message)s")
    args = parse_arguments(argv)
    inputs = tp.labelled_inputs(args.results, args.labels)
    manifest = tp.read_manifest(args.real_manifest)
    values = pd.concat([collect_values(label, folder, args, manifest) for label, folder in inputs],
                       ignore_index=True)
    if values.empty:
        logger.error(f"No {args.set} values in any results folder")
        return 1
    configs = [label for label, _ in inputs if label in set(values["configuration"])]
    models = sorted(values["model"].unique(), key=tp.model_sort_key)
    g = values.groupby(["configuration", "model", "metric"])["value"]
    summary = g.agg(n_seeds="count", mean="mean", sd=lambda v: v.std(ddof=1), min="min", max="max").reset_index()
    base = values[values["metric"] == "pr_auc_random"].groupby("configuration")["value"].agg(["mean", "min", "max"])
    for c, r in base.iterrows():
        if r["max"] - r["min"] > 1e-3:
            logger.warning(f"{c}: the lens fraction differs between runs ({r['min']:.4f}-{r['max']:.4f}): "
                           f"the runs were scored on different images")
    for metric in args.metrics:
        for c in configs:
            s = summary[(summary["configuration"] == c) & (summary["metric"] == metric)]
            logger.info(f"{args.set} {metric} {c}: " + ", ".join(
                f"{r.model} {r.mean:.3f} ± {r.sd:.3f} (n={r.n_seeds})" for r in s.itertuples()))

    tp.setup_style()
    n = len(args.metrics)
    fig, axes = plt.subplots(1, n, figsize=(tp.TEXT_WIDTH, 2.5), squeeze=False)
    width = 0.7
    offsets = (np.arange(len(models)) - (len(models) - 1) / 2) * (width / max(len(models), 1))
    for ax, metric in zip(axes[0], args.metrics):
        for k, model in enumerate(models):
            color, marker = tp.MODEL_COLORS.get(model, tp.GREY), tp.MODEL_MARKERS.get(model, "o")
            for i, c in enumerate(configs):
                v = values[(values["configuration"] == c) & (values["model"] == model) & (values["metric"] == metric)]
                if v.empty:
                    continue
                x = i + offsets[k]
                vals = v["value"].to_numpy()
                ax.scatter(np.full(vals.size, x + 0.06), vals, s=9, facecolors="none", edgecolors=color, lw=0.6,
                           marker=marker, alpha=0.7, zorder=2)
                sd = vals.std(ddof=1) if vals.size > 1 else 0
                ax.errorbar(x - 0.03, vals.mean(), yerr=sd if vals.size > 1 else None, fmt=marker, color=color,
                            ms=5, mec="white", mew=0.6, elinewidth=1.0, capsize=2, capthick=0.8, zorder=3)
        if metric == "roc_auc":
            ax.axhline(0.5, color=tp.GREY, lw=0.8, ls="--", zorder=0)
            ax.text(len(configs) - 0.5, 0.5, "chance", ha="right", va="bottom", fontsize=6.5, color=tp.GREY)
        if metric == "pr_auc":
            for i, c in enumerate(configs):
                if c in base.index:
                    ax.plot([i - 0.45, i + 0.45], [base.loc[c, "mean"]] * 2, color=tp.GREY, lw=0.8, ls="--",
                            zorder=0)
        ax.set_xticks(range(len(configs)))
        ax.set_xticklabels(configs, fontsize=8)
        ax.set_xlim(-0.6, len(configs) - 0.4)
        ax.set_title(METRIC_LABELS[metric])
        ax.grid(True, axis="y")
        ax.tick_params(axis="x", length=0)
        lo, hi = ax.get_ylim()
        if metric in ("roc_auc",):
            ax.set_ylim(min(lo, 0.45), max(hi, 0.55))
        if metric == "pr_auc":
            ax.set_ylim(0, hi)
    handles = [Line2D([], [], color=tp.MODEL_COLORS.get(m, tp.GREY), marker=tp.MODEL_MARKERS.get(m, "o"), ls="none",
                      ms=5, mec="white", mew=0.6) for m in models]
    labels = [tp.model_label(m) for m in models]
    if "pr_auc" in args.metrics or "roc_auc" in args.metrics:
        handles.append(Line2D([], [], color=tp.GREY, lw=0.8, ls="--"))
        labels.append("Random classifier")
    fig.tight_layout(w_pad=1.0, rect=(0, 0.1, 1, 1))
    fig.legend(handles, labels, loc="lower center", ncol=len(labels), bbox_to_anchor=(0.5, 0.0), fontsize=7.5,
               handletextpad=0.3, columnspacing=1.2)

    out = Path(args.output_dir)
    tp.save_figure(fig, out / args.name, args.png)
    values.to_csv(out / f"{args.name}_runs.csv", index=False)
    summary.to_csv(out / f"{args.name}_summary.csv", index=False)
    logger.info(f"Set: {args.set} ({SET_TITLES.get(args.set, args.set)}); sources: "
                f"{values.groupby('source').size().to_dict()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
