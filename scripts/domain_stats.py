#!/usr/bin/env python3
"""Per-band background and noise of the synthetic and real cutouts (TODO W23, thesis table tab:method-domain-stats).

    python scripts/domain_stats.py --sets prism real --output_dir /tmp/w23 --max_per_source 60 --png   # laptop check
    python scripts/domain_stats.py --sets mirage prism real --output_dir results/roihu/domain_stats --workers 32
                                                                        # Roihu: the LENSDET_* paths, full sets

Images come from datasets/sources.py exactly as the pipelines read them (so --prism_dir / --prism_lens_dir +
--prism_nonlens_dir / --mirage_dir / --cosmos_root and the LENSDET_* environment variables apply): every file of the
chosen sets, corrupted files dropped (datasets/quality.py), each cutout brought to 4 x 300 x 300 (the 400-px PRISM
non-lenses are centre-cropped, as the models see them), values in MJy/sr. --max_per_source N draws N files per source
with --sample_seed instead (a quick check, like the 60-cutout spot check in methodology.tex).

Estimators, per image and band (NaN/inf pixels are ignored; fewer than 100 usable pixels gives NaN):
    sky       (default, the table) the pixels of a --border px wide frame along the cutout edges (30 px = 0.9";
              the cutouts are centred on the target, so the frame is at least 3.6" from it), 3-sigma clipped
              iteratively around the median with sigma = 1.4826 x MAD (at most 10 rounds), so that field galaxies
              and the wings of the target do not raise the estimates. background = median of the kept pixels,
              noise = 1.4826 x their median absolute deviation.
    full      the same median and 1.4826 x MAD over every pixel of the cutout, unclipped. methodology.tex does not say
              which pixels the 60-cutout spot check used; on 60 laptop cutouts per source this estimator reproduces
              its numbers (e.g. PRISM background 0.0036 in F115W/F150W, noise 0.030/0.027/0.023/0.025), so the spot
              check most likely used it. It counts the target's light as "background", hence the default 'sky'.
The summary statistic per set and band is the median over images (with the 16th and 84th percentiles), as in the
thesis table. Two extra columns help to read the background: skymean_sky, the sigma-clipped MEAN of the sky pixels,
and quantstep_sky, the median spacing of the distinct sky pixel values. The laptop's PRISM .npy cutouts are quantised
in steps of about 0.002 MJy/sr, comparable to their background level, so their median background can only take a few
values; the clipped mean is not quantised.

Writes to --output_dir:
    <name>_per_image.csv   set, source, file, band, n_sky_px, background_sky, noise_sky, background_full, noise_full,
                           skymean_sky, quantstep_sky
    <name>_summary.csv     per set (and per source) x band x estimator: n_images, median, p16, p84, mean
    <name>_table.tex       booktabs tabular in the layout of tab:method-domain-stats (background and noise per set),
                           medians over images of the chosen --estimator, with the synthetic / real ratios as a comment
    <name>_hist.pdf        histograms per band (columns) of background and noise (rows), synthetic vs real
"""
import argparse
import logging
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import thesis_plots as tp  # noqa: E402  (sets the Agg backend)
import matplotlib.pyplot as plt  # noqa: E402
from datasets.quality import drop_corrupted, load_array, to_target_shape  # noqa: E402
from datasets.sources import (add_data_arguments, mirage_samples, prism_samples_from_args, real_dirs,  # noqa: E402
                              real_samples)

logger = logging.getLogger("domain_stats")
SET_LABELS = {"prism": "PRISM", "mirage": "MIRAGE", "real": "real"}
SET_COLORS = {"prism": tp.OKABE_ITO["vermillion"], "mirage": tp.OKABE_ITO["orange"], "real": tp.OKABE_ITO["blue"]}
SET_STYLES = {"prism": "-", "mirage": "-.", "real": "--"}
MIN_PIXELS = 100
MAD_SIGMA = 1.4826


def parse_arguments(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--sets", nargs="+", choices=list(SET_LABELS), default=["prism", "real"],
                   help="Image sets to measure (synthetic first). MIRAGE needs --mirage_dir / LENSDET_MIRAGE_DIR")
    p.add_argument("--max_per_source", type=int, help="At most this many files per source (random, --sample_seed)")
    p.add_argument("--sample_seed", type=int, default=0)
    p.add_argument("--border", type=int, default=30, help="Width in px of the edge frame used as sky")
    p.add_argument("--clip_sigma", type=float, default=3.0)
    p.add_argument("--estimator", choices=["sky", "full"], default="sky", help="Estimator in the table and figure")
    p.add_argument("--workers", type=int, default=8, help="Processes that read the files")
    p.add_argument("--decimals", type=int, default=4, help="Decimals in the LaTeX table")
    tp.add_output_arguments(p, "domain_stats")
    add_data_arguments(p.add_argument_group("data (datasets/sources.py)"))
    return p.parse_args(argv)


# --------------------------------------------------------------------------------------
def robust_stats(x):
    """(median, 1.4826 x MAD) of the finite values of x; NaN if fewer than MIN_PIXELS."""
    x = x[np.isfinite(x)]
    if x.size < MIN_PIXELS:
        return np.nan, np.nan
    med = np.median(x)
    return float(med), float(MAD_SIGMA * np.median(np.abs(x - med)))


def clipped_pixels(x, k, max_iter=10):
    """The finite values of x left after iterative k-sigma clipping around the median (sigma = 1.4826 x MAD)."""
    x = x[np.isfinite(x)]
    for _ in range(max_iter):
        if x.size < MIN_PIXELS:
            break
        med, sigma = robust_stats(x)
        if not sigma > 0:
            break
        keep = np.abs(x - med) <= k * sigma
        if keep.all():
            break
        x = x[keep]
    return x


def quantisation_step(x):
    """Median spacing of the distinct pixel values (~0 for continuous data). The laptop's PRISM .npy cutouts are
    quantised in steps of about 0.002 MJy/sr, which also quantises their median background; the sigma-clipped mean
    (skymean_sky) is not quantised."""
    u = np.unique(x[np.isfinite(x)])
    return float(np.median(np.diff(u))) if u.size > 1 else np.nan


def border_mask(h, w, border):
    m = np.ones((h, w), bool)
    m[border:h - border, border:w - border] = False
    return m


def measure(task):
    """Per-band statistics of one file: list of dicts (one per band), or an error string."""
    path, border, k = task
    try:
        x = to_target_shape(np.asarray(load_array(path), dtype=np.float64))
    except Exception as e:  # noqa: BLE001 - reported per file, the run goes on
        return f"{type(e).__name__}: {e}"
    frame = border_mask(*x.shape[1:], border)
    rows = []
    for b, band in enumerate(tp.BANDS):
        sky = clipped_pixels(x[b][frame], k)
        bg_sky, noise_sky = robust_stats(sky)
        bg_full, noise_full = robust_stats(x[b].ravel())
        rows.append({"band": band, "n_sky_px": int(sky.size), "background_sky": bg_sky, "noise_sky": noise_sky,
                     "background_full": bg_full, "noise_full": noise_full,
                     "skymean_sky": float(sky.mean()) if sky.size >= MIN_PIXELS else np.nan,
                     "quantstep_sky": quantisation_step(x[b][frame])})
    return rows


# --------------------------------------------------------------------------------------
def gather_samples(args):
    """{set: [Sample]} from datasets.sources, subsampled per source and with corrupted files dropped."""
    out = {}
    for s in args.sets:
        try:
            if s == "prism":
                samples = prism_samples_from_args(args, need_groups=False)
            elif s == "mirage":
                samples = mirage_samples(args.mirage_dir)
            else:
                samples = real_samples(args.real_manifest, args.cosmos_root, real_dirs(args))
        except (FileNotFoundError, ValueError) as e:
            logger.warning(f"{s}: skipped, data not available ({e})")
            continue
        rng = np.random.default_rng(args.sample_seed)
        by_source = {}
        for x in samples:
            by_source.setdefault(x.source, []).append(x)
        chosen = []
        for source in sorted(by_source):
            group = sorted(by_source[source], key=lambda x: x.path)
            if args.max_per_source and len(group) > args.max_per_source:
                group = [group[i] for i in sorted(rng.choice(len(group), args.max_per_source, replace=False))]
            chosen += group
        chosen, _ = drop_corrupted(chosen, logger=logger)
        counts = pd.Series([x.source for x in chosen]).value_counts().to_dict()
        logger.info(f"{s}: {len(chosen)} images {counts}")
        out[s] = chosen
    return out


def summarise(per_image):
    long = per_image.melt(id_vars=["set", "source", "file", "band"],
                          value_vars=["background_sky", "noise_sky", "background_full", "noise_full", "skymean_sky",
                                      "quantstep_sky"],
                          var_name="stat_estimator", value_name="value")
    long[["statistic", "estimator"]] = long["stat_estimator"].str.split("_", expand=True)
    rows = []
    for level, keys in (("set", ["set"]), ("source", ["set", "source"])):
        for key, g in long.groupby(keys + ["band", "statistic", "estimator"]):
            v = g["value"].dropna()
            rows.append({"level": level, "set": key[0], "source": key[1] if level == "source" else "all",
                         "band": key[-3], "statistic": key[-2], "estimator": key[-1], "n_images": len(v),
                         "n_nan": int(g["value"].isna().sum()),
                         "median": v.median(), "p16": v.quantile(0.16), "p84": v.quantile(0.84), "mean": v.mean()})
    S = pd.DataFrame(rows)
    S["_b"] = S["band"].map(tp.BANDS.index)
    return S.sort_values(["level", "set", "source", "statistic", "estimator", "_b"]).drop(columns="_b")


def tex_table(S, sets, estimator, decimals):
    s = S[(S["level"] == "set") & (S["estimator"] == estimator)].set_index(["set", "statistic", "band"])
    n = S[(S["level"] == "set") & (S["estimator"] == estimator)].groupby("set")["n_images"].max()
    how = ("edge frame, 3-sigma clipped" if estimator == "sky" else "all pixels")
    lines = [f"% Median over images of the per-image background (median) and noise (1.4826 x MAD) per band, in "
             f"MJy/sr; {how} (scripts/domain_stats.py, estimator '{estimator}')",
             "% Images: " + ", ".join(f"{SET_LABELS[x]} {int(n[x])}" for x in sets if x in n)]
    real = "real" if "real" in sets else None
    for x in sets:  # noise as a ratio; background as an offset (the real sky is about 0, so a ratio means little)
        if real and x != real and (x, "noise", tp.BANDS[0]) in s.index:
            lines.append(f"% noise ratio {SET_LABELS[x]} / real: " + " ".join(
                f"{s.loc[(x, 'noise', b), 'median'] / s.loc[(real, 'noise', b), 'median']:.2f}" for b in tp.BANDS))
            lines.append(f"% background offset {SET_LABELS[x]} - real (MJy/sr): " + " ".join(
                f"{s.loc[(x, 'background', b), 'median'] - s.loc[(real, 'background', b), 'median']:.4f}"
                for b in tp.BANDS))
    extra = S[(S["level"] == "set") & (S["estimator"] == "sky")].set_index(["set", "statistic", "band"])
    for stat, what in (("skymean", "sigma-clipped MEAN sky level (not quantised like a median)"),
                       ("quantstep", "median spacing of distinct pixel values (quantisation step)")):
        for x in sets:
            if (x, stat, tp.BANDS[0]) in extra.index:
                lines.append(f"% {what}, {SET_LABELS[x]}: "
                             + " ".join(f"{extra.loc[(x, stat, b), 'median']:.2g}" for b in tp.BANDS))
    lines += ["\\begin{tabular}{lcccc}", "\\toprule", "Statistic & " + " & ".join(tp.BANDS) + " \\\\", "\\midrule"]
    for stat in ("background", "noise"):
        for x in sets:
            if (x, stat, tp.BANDS[0]) not in s.index:
                continue
            nd = decimals if stat == "background" else decimals - 1
            cells = [f"{s.loc[(x, stat, b), 'median']:.{nd}f}" for b in tp.BANDS]
            cells = [c[1:] if c.startswith("-") and float(c) == 0 else c for c in cells]  # no "-0.0000"
            lines.append(f"{stat.capitalize()}, {SET_LABELS[x]} & " + " & ".join(cells) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}", ""]
    return "\n".join(lines)


def histogram_figure(per_image, sets, estimator):
    tp.setup_style()
    """Rows: background, noise; columns: bands. Step histograms per set, each normalised to the fraction of that set's
    images (so sets of different size compare), the set's median as a thin vertical line. Values in 1e-3 MJy/sr; the
    x range is the 0.5-99.5th percentile of all sets (values outside are piled into the edge bins)."""
    from matplotlib.lines import Line2D
    tp.setup_style()
    fig, axes = plt.subplots(2, 4, figsize=(tp.TEXT_WIDTH, 3.3))
    for row, stat in enumerate(("background", "noise")):
        col_name = f"{stat}_{estimator}"
        for c, band in enumerate(tp.BANDS):
            ax = axes[row, c]
            d = per_image[per_image["band"] == band]
            vals = {x: 1e3 * d.loc[d["set"] == x, col_name].dropna().to_numpy() for x in sets}
            allv = np.concatenate([v for v in vals.values()]) if vals else np.array([])
            if not allv.size:
                ax.set_axis_off()
                continue
            lo, hi = np.percentile(allv, [0.5, 99.5])
            pad = 0.05 * (hi - lo) or 1e-3
            bins = np.linspace(lo - pad, hi + pad, 41)
            for x in sets:
                v = vals[x]
                if not v.size:
                    continue
                ax.hist(np.clip(v, bins[0], bins[-1]), bins=bins, weights=np.full(v.size, 1.0 / v.size),
                        histtype="step", color=SET_COLORS[x], ls=SET_STYLES[x], lw=1.1)
                ax.axvline(np.median(v), color=SET_COLORS[x], ls=SET_STYLES[x], lw=0.7, alpha=0.8)
            ax.tick_params(labelsize=7)
            ax.set_ylim(0, None)
            if row == 0:
                ax.set_title(band, loc="center")
            if c == 0:
                ax.set_ylabel(f"{stat.capitalize()}\nfraction of images")
            if row == 1:
                ax.set_xlabel("$10^{-3}$ MJy sr$^{-1}$", fontsize=7)
    handles = [Line2D([], [], color=SET_COLORS[x], ls=SET_STYLES[x], lw=1.1) for x in sets]
    labels = [SET_LABELS[x][0].upper() + SET_LABELS[x][1:] for x in sets]
    fig.legend(handles, labels, loc="upper center", ncol=len(labels), bbox_to_anchor=(0.5, 1.05))
    fig.tight_layout(h_pad=0.6, w_pad=0.3)
    return fig


def main(argv=None):
    logging.basicConfig(level=logging.INFO, format="%(levelname)s - %(message)s")
    args = parse_arguments(argv)
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    samples = gather_samples(args)
    if not samples:
        logger.error("No image set could be read")
        return 1
    sets = [s for s in args.sets if s in samples]

    tasks, meta = [], []
    for s, group in samples.items():
        for x in group:
            tasks.append((x.path, args.border, args.clip_sigma))
            meta.append((s, x.source, x.path))
    rows, failed = [], 0
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for i, (res, (s, source, path)) in enumerate(zip(pool.map(measure, tasks, chunksize=16), meta), 1):
            if isinstance(res, str):
                failed += 1
                logger.warning(f"{path}: {res}")
            else:
                rows += [{"set": s, "source": source, "file": path, **r} for r in res]
            if i % 1000 == 0 or i == len(tasks):
                logger.info(f"Measured {i} / {len(tasks)} files")
    per_image = pd.DataFrame(rows)
    nan_rows = per_image[["background_sky", "noise_sky"]].isna().any(axis=1).sum()
    if failed or nan_rows:
        logger.warning(f"{failed} files could not be read; {nan_rows} image-bands with < {MIN_PIXELS} usable sky "
                       f"pixels (NaN)")

    per_image.to_csv(out / f"{args.name}_per_image.csv", index=False)
    S = summarise(per_image)
    S.to_csv(out / f"{args.name}_summary.csv", index=False)
    (out / f"{args.name}_table.tex").write_text(tex_table(S, sets, args.estimator, args.decimals))
    tp.save_figure(histogram_figure(per_image, sets, args.estimator), out / f"{args.name}_hist", args.png)

    show = S[(S["level"] == "set")].pivot_table(index=["statistic", "estimator", "set"], columns="band",
                                                values="median")[list(tp.BANDS)]
    print(show.to_string(float_format=lambda v: f"{v:.4f}"))
    logger.info(f"Wrote {args.name}_per_image.csv, _summary.csv, _table.tex and _hist.pdf to {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
