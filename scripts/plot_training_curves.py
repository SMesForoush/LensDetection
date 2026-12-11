#!/usr/bin/env python3
"""Training and validation loss per epoch, mean +- sd over seeds per architecture (TODO W33).

    python scripts/plot_training_curves.py results/roihu/e27 --output_dir ../Master-thesis/figures
    python scripts/plot_training_curves.py results/roihu/e27 results/roihu/e27_prism --labels MIRAGE PRISM \
        --output_dir ../Master-thesis/figures --name training_curves_configs

Input: one or more results folders (the <results>/<model>/seed_<s>/ layout of scripts/run_seeds.sh), each searched
for training_history.json (pipelines/common.py::run_finetuning: train_loss and val_loss per epoch). One row of panels
per results folder (labelled by --labels, else by the training data in system_info.json), one panel per architecture.

Early stopping: the seeds of an architecture stop at different epochs. At epoch e the statistics are taken over the
seeds that were still training at epoch e, i.e. that have a value for that epoch; finished runs are not padded or
carried forward. Where fewer than --min_seeds (2) are left, the curve continues as a thin line without a band; the
number of seeds still training at each epoch is in the CSV. A small tick on the x axis marks each seed's best epoch
(lowest validation loss, the checkpoint that is evaluated).

Statistic: the losses span several decades (2 down to 1e-4), so by default the axis is logarithmic and the curve is
the mean over seeds of log10(loss) (the geometric mean) with a band of +- one sample sd (ddof = 1) of log10(loss),
i.e. geometric mean x/÷ geometric sd; an arithmetic mean - sd is often negative there and cannot be drawn on a log
axis. --linear draws the arithmetic mean +- sample sd on a linear axis instead. Losses are clipped at 1e-6 before the
log. The CSV has both. Runs without a training_history.json (e.g. an unfinished run) are listed in the log and
skipped.

Writes to --output_dir: <name>.pdf (and .png with --png) and <name>.csv (folder, model, epoch, split, n_seeds, mean,
sd, geo_mean, sd_log10, min, max).
"""
import argparse
import logging
import warnings
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import thesis_plots as tp  # noqa: E402  (sets the Agg backend)
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

logger = logging.getLogger("plot_training_curves")
SPLITS = (("train_loss", "Training", "-"), ("val_loss", "Validation", "--"))
LOSS_FLOOR = 1e-6  # losses are clipped here before taking logs (a converged training loss can be printed as 0)


def parse_arguments(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("results", nargs="+", help="Results folders (or LABEL=folder)")
    p.add_argument("--labels", nargs="+", help="One label per results folder (default: its training data)")
    p.add_argument("--models", nargs="+", help="Only these architectures (default: all found)")
    p.add_argument("--linear", action="store_true", help="Linear loss axis instead of logarithmic")
    p.add_argument("--min_seeds", type=int, default=2, help="Draw the mean +- sd band only with this many seeds")
    tp.add_output_arguments(p, "training_curves")
    return p.parse_args(argv)


def load_histories(folder, models=None):
    """{model: {seed: history dict}} for every run with a training_history.json."""
    runs = tp.collect_runs(folder, models)
    out = {}
    for r in runs.itertuples():
        f = Path(r.run_dir) / "training_history.json"
        if not f.is_file():
            logger.warning(f"{r.run_dir}: no training_history.json (unfinished run?); skipped")
            continue
        out.setdefault(r.model, {})[int(r.seed)] = tp.read_json(f)
    return out


def stack(histories, key):
    """(epochs x seeds) array, NaN after a seed stopped. Epochs are numbered from 1."""
    curves = [np.asarray(h.get(key, []), dtype=float) for h in histories.values()]
    n = max((len(c) for c in curves), default=0)
    A = np.full((n, len(curves)), np.nan)
    for j, c in enumerate(curves):
        A[:len(c), j] = c
    return A


def main(argv=None):
    logging.basicConfig(level=logging.INFO, format="%(levelname)s - %(message)s")
    args = parse_arguments(argv)
    inputs = tp.labelled_inputs(args.results, args.labels)
    data = [(label, load_histories(folder, args.models)) for label, folder in inputs]
    models = sorted({m for _, h in data for m in h}, key=tp.model_sort_key)
    if not models:
        logger.error("No training_history.json found")
        return 1

    tp.setup_style()
    nrows, ncols = len(data), len(models)
    fig, axes = plt.subplots(nrows, ncols, figsize=(tp.TEXT_WIDTH, 0.4 + 1.9 * nrows), sharex=True, sharey=True,
                             squeeze=False)
    rows = []
    for i, (label, hist) in enumerate(data):
        for j, model in enumerate(models):
            ax = axes[i, j]
            color = tp.MODEL_COLORS.get(model, tp.GREY)
            h = hist.get(model, {})
            if not h:
                ax.text(0.5, 0.5, "no runs", transform=ax.transAxes, ha="center", va="center", color=tp.GREY)
            for key, split, ls in SPLITS:
                A = stack(h, key)
                if not A.size:
                    continue
                epochs = np.arange(1, len(A) + 1)
                n = np.sum(np.isfinite(A), axis=1)
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", RuntimeWarning)
                    mean = np.nanmean(A, axis=1)
                    sd = np.where(n >= 2, np.nanstd(A, axis=1, ddof=1), np.nan)
                    lo, hi = np.nanmin(A, axis=1), np.nanmax(A, axis=1)
                    logA = np.log10(np.clip(A, LOSS_FLOOR, None))
                    gmean = 10 ** np.nanmean(logA, axis=1)
                    gsd = np.where(n >= 2, np.nanstd(logA, axis=1, ddof=1), np.nan)
                for e, k, m_, s_, g_, gs_, l_, h_ in zip(epochs, n, mean, sd, gmean, gsd, lo, hi):
                    rows.append({"folder": label, "model": model, "epoch": int(e), "split": key, "n_seeds": int(k),
                                 "mean": m_, "sd": s_, "geo_mean": g_, "sd_log10": gs_, "min": l_, "max": h_})
                if args.linear:
                    centre, band_lo, band_hi = mean, mean - sd, mean + sd
                else:
                    centre, band_lo, band_hi = gmean, gmean / 10 ** gsd, gmean * 10 ** gsd
                many = n >= args.min_seeds
                ax.plot(epochs, np.where(many, centre, np.nan), color=color, ls=ls, lw=1.3)
                # where fewer seeds are left: thin line, joined to the last multi-seed epoch
                few = ~many
                if few.any():
                    start = max(int(np.argmax(few)) - 1, 0)
                    ax.plot(epochs[start:], centre[start:], color=color, ls=ls, lw=0.6, alpha=0.8)
                ax.fill_between(epochs, band_lo, band_hi, where=many, color=color,
                                alpha=0.2 if ls == "-" else 0.12, lw=0)
            for seed, hh in h.items():  # best epoch of each seed
                v = np.asarray(hh.get("val_loss", []), dtype=float)
                if v.size and np.isfinite(v).any():
                    ax.plot(int(np.nanargmin(v)) + 1, 0, marker="|", color=color, ms=6, mew=1.0,
                            transform=ax.get_xaxis_transform(), clip_on=False)
            if not args.linear:
                ax.set_yscale("log")
            ax.grid(True, which="major", axis="y")
            if i == 0:
                ax.set_title(tp.model_label(model))
            if h:
                ax.text(0.97, 0.97, f"{len(h)} seed{'s' * (len(h) != 1)}", transform=ax.transAxes, ha="right",
                        va="top", fontsize=7, color=tp.GREY)
            if i == nrows - 1:
                ax.set_xlabel("Epoch")
        axes[i, 0].set_ylabel("Cross-entropy loss" if nrows == 1 else f"{label}\ncross-entropy loss")
    if not args.linear:  # y range from the plotted centre lines, at most 4 decades
        vals = np.array([r["geo_mean"] for r in rows if np.isfinite(r["geo_mean"])])
        if vals.size:
            top = vals.max() * 2.5
            axes[0, 0].set_ylim(max(vals.min() * 0.5, top * 1e-4), top)
    else:
        axes[0, 0].set_ylim(0, None)
    handles = [Line2D([], [], color="#333333", ls=ls, lw=1.3) for _, _, ls in SPLITS] + \
        [Line2D([], [], color="#333333", marker="|", ls="none", ms=6, mew=1.0)]
    labels = [f"{split} loss" for _, split, _ in SPLITS] + ["Best epoch of a seed"]
    fig.tight_layout(w_pad=0.5, rect=(0, 0.06 / nrows ** 0.5, 1, 1))
    fig.legend(handles, labels, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.02), fontsize=7.5)

    out = Path(args.output_dir)
    tp.save_figure(fig, out / args.name, args.png)
    pd.DataFrame(rows).to_csv(out / f"{args.name}.csv", index=False)
    for label, hist in data:
        for model in models:
            lengths = {s: len(h.get("train_loss", [])) for s, h in sorted(hist.get(model, {}).items())}
            logger.info(f"{label} {model}: epochs per seed {lengths}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
