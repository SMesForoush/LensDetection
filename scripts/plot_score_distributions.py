#!/usr/bin/env python3
"""P(lens) distributions per class and source, synthetic test set vs real set, with the frozen threshold (TODO W33).

    python scripts/plot_score_distributions.py results/roihu/e27 --output_dir ../Master-thesis/figures --name scores_e27
    python scripts/plot_score_distributions.py results/roihu/e27 --real_subset test_region --output_dir ... \
        --name scores_e27_heldout        # only the real images of each run's test sky region

Input: one results folder (the <results>/<model>/seed_<s>/ layout), each run holding test_predictions.csv (its own
test split: PRISM, MIRAGE or real, by its --train_data) and real_predictions.csv (pipelines/evaluate_real.py). One
column per architecture; row 1 = the run's test split, row 2 = the real COSMOS-Web set.

Which seed (--seed_choice):
    median  (default) per architecture, the run with the median real-data ROC-AUC (the lower middle one for an even
            number of seeds, ties by seed), the same run scripts/error_analysis.py codes (thesis section "Structured
            error analysis"). Its frozen threshold (chosen on its own validation set) is the vertical line.
    pool    all seeds pooled (each seed's predictions count once, so per-source fractions are unchanged); every
            seed's threshold is drawn as a thin vertical line, since the threshold differs between seeds.

Histograms: 25 equal bins on [0, 1], one step line per data source, each normalised to the fraction of that source's
images, so a source of 78 lenses and one of 2,608 non-lenses are on the same scale. The y axis is logarithmic (most
scores pile up near 0 or 1); --linear for a linear one. --real_subset test_region keeps only the real images of each
run's --test_region (as held_out_region in real_results.json; needed for models trained on real images or MIRAGE),
region<N> a given sky region; rows are matched to regions through the real manifest (--real_manifest).

Writes to --output_dir: <name>.pdf (+ .png with --png) and <name>.csv (model, seeds, set, source, n, median and
quartiles of P(lens), fraction above the threshold).
"""
import argparse
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import thesis_plots as tp  # noqa: E402  (sets the Agg backend)
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

logger = logging.getLogger("plot_score_distributions")


def parse_arguments(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("results", help="Results folder (searched for run directories)")
    p.add_argument("--models", nargs="+", help="Only these architectures")
    p.add_argument("--seed_choice", choices=["median", "pool"], default="median")
    p.add_argument("--real_subset", default="all", help="all, test_region or region<N>")
    p.add_argument("--real_manifest", help="Real manifest (default: datasets/cosmos_real_manifest.csv)")
    p.add_argument("--bins", type=int, default=25)
    p.add_argument("--linear", action="store_true", help="Linear y axis")
    p.add_argument("--no_synthetic", action="store_true", help="Only the real-set row")
    tp.add_output_arguments(p, "score_distributions")
    return p.parse_args(argv)


def runs_to_use(runs, choice):
    """{model: DataFrame of the runs used}."""
    out = {}
    for model, g in runs.groupby("model", sort=False):
        g = g[g["has_real_predictions"] | g["has_test_predictions"]]
        if g.empty:
            logger.warning(f"{model}: no predictions; skipped")
            continue
        if choice == "median":
            r = tp.median_seed_run(g)
            logger.info(f"{model}: seed {r['seed']} (median real ROC-AUC {r['real_roc_auc']}) of seeds "
                        f"{g['seed'].tolist()}")
            out[model] = g[g["run_dir"] == r["run_dir"]]
        else:
            out[model] = g
    return out


def load(rows, filename, manifest, subset):
    frames = []
    for r in rows.itertuples():
        f = Path(r.run_dir) / filename
        if not f.is_file():
            logger.warning(f"{r.run_dir}: no {filename}")
            continue
        P = tp.read_predictions(r.run_dir, filename, manifest if filename.startswith("real") else None)
        if filename.startswith("real"):
            P = tp.subset_real(P, subset, r.test_region)
        frames.append(P.assign(seed=r.seed, threshold=r.threshold))
    return pd.concat(frames, ignore_index=True) if frames else None


def main(argv=None):
    logging.basicConfig(level=logging.INFO, format="%(levelname)s - %(message)s")
    args = parse_arguments(argv)
    runs = tp.collect_runs(args.results, args.models)
    if runs.empty:
        logger.error(f"No runs under {args.results}")
        return 1
    chosen = runs_to_use(runs, args.seed_choice)
    models = sorted(chosen, key=tp.model_sort_key)
    manifest = tp.read_manifest(args.real_manifest)
    tp.warn_if_not_external(runs, args.real_subset)
    modes = runs["train_data"].dropna().unique()
    train_label = tp.TRAIN_DATA_LABELS.get(modes[0], modes[0]) if len(modes) == 1 else "own"
    real_title = {"all": "Real COSMOS-Web set", "test_region": "Real set, held-out test region"}.get(
        args.real_subset, f"Real set, {args.real_subset}")
    sets = ([("test_predictions.csv", f"{train_label} test split")] if not args.no_synthetic else []) + \
        [("real_predictions.csv", real_title)]

    tp.setup_style()
    bins = np.linspace(0, 1, args.bins + 1)
    ncols = len(models)
    fig = plt.figure(figsize=(tp.TEXT_WIDTH, 0.35 + 1.75 * len(sets)))
    gs = fig.add_gridspec(len(sets), ncols + 1, width_ratios=[1] * ncols + [0.95], wspace=0.12, hspace=0.18)
    axes = np.empty((len(sets), ncols), dtype=object)
    for i in range(len(sets)):
        for j in range(ncols):
            axes[i, j] = fig.add_subplot(gs[i, j], sharex=axes[0, 0] if i or j else None,
                                         sharey=axes[i, 0] if j else None)
    stats, legend_sources = [], [dict() for _ in sets]
    for j, model in enumerate(models):
        rows = chosen[model]
        for i, (filename, set_title) in enumerate(sets):
            ax = axes[i, j]
            P = load(rows, filename, manifest, args.real_subset)
            if P is None or P.empty:
                ax.text(0.5, 0.5, "no predictions", transform=ax.transAxes, ha="center", va="center",
                        color=tp.GREY, fontsize=7)
                continue
            for source in sorted(P["data_source"].unique(), key=tp.source_sort_key):
                s = P.loc[P["data_source"] == source, "lens_probability"].to_numpy()
                ls, color = tp.SOURCE_LINESTYLES.get(source, "-"), tp.SOURCE_COLORS.get(source, tp.GREY)
                ax.hist(s, bins=bins, weights=np.full(s.size, 1 / s.size), histtype="step", color=color, ls=ls,
                        lw=1.2)
                legend_sources[i][source] = (color, ls, s.size)
                thr = P.loc[P["data_source"] == source, "threshold"].to_numpy(dtype=float)
                stats.append({"model": model, "seeds": " ".join(str(x) for x in sorted(P["seed"].unique())),
                              "set": filename.replace("_predictions.csv", ""), "source": source, "n": s.size,
                              "median": np.median(s), "q25": np.quantile(s, 0.25), "q75": np.quantile(s, 0.75),
                              "frac_above_threshold": float(np.mean(s >= thr))})
            thresholds = sorted(P["threshold"].dropna().unique())
            for t in thresholds:
                ax.axvline(t, color="#222222", lw=0.8 if len(thresholds) == 1 else 0.5, ls="-", zorder=0)
            if len(thresholds) == 1:
                t = thresholds[0]
                ax.text(t, 0.99, f" $t$ = {tp.fmt_threshold(t)} " if t < 0.7 else f"$t$ = {tp.fmt_threshold(t)} ",
                        transform=ax.get_xaxis_transform(), ha="left" if t < 0.7 else "right", va="top", fontsize=7)
            if not args.linear:
                ax.set_yscale("log")
            ax.set_xlim(0, 1)
            ax.set_xticks([0, 0.5, 1])
            ax.set_xticklabels(["0", "0.5", "1"])
            if i == 0:
                n_seed = len(rows)
                ax.set_title(tp.model_label(model), fontsize=8.5)
                ax.text(0.98, 0.99, f"seed {rows['seed'].iloc[0]}" if n_seed == 1 else f"{n_seed} seeds pooled",
                        transform=ax.transAxes, ha="right", va="top", fontsize=6.5, color=tp.GREY)
            if i == len(sets) - 1:
                ax.set_xlabel("$P(\\mathrm{lens})$")
            else:
                ax.tick_params(labelbottom=False)
            if j == 0:
                ax.set_ylabel("Fraction of images", fontsize=8)
            else:
                ax.tick_params(labelleft=False)
    for i, (_, set_title) in enumerate(sets):
        if not args.linear:
            n_max = max((v[2] for v in legend_sources[i].values()), default=1000)
            axes[i, 0].set_ylim(max(0.5 / n_max, 1e-4), 1.6)
        lax = fig.add_subplot(gs[i, ncols])
        lax.set_axis_off()
        order = sorted(legend_sources[i], key=tp.source_sort_key)
        handles = [Line2D([], [], color=legend_sources[i][s][0], ls=legend_sources[i][s][1], lw=1.2) for s in order]
        handles.append(Line2D([], [], color="#222222", lw=0.8))
        labels = [tp.source_label(s).replace("Visually checked", "Checked") for s in order]
        labels.append("Frozen threshold $t$" + ("\n(one per seed)" if args.seed_choice == "pool" else ""))
        lax.legend(handles, labels, loc="center left", bbox_to_anchor=(-0.02, 0.5), fontsize=7, title=set_title,
                   title_fontsize=7.5, alignment="left", handlelength=2.0)

    out = Path(args.output_dir)
    tp.save_figure(fig, out / args.name, args.png)
    pd.DataFrame(stats).to_csv(out / f"{args.name}.csv", index=False)
    return 0


if __name__ == "__main__":
    sys.exit(main())
