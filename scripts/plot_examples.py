#!/usr/bin/env python3
"""Example cutouts per data source and type as Lupton asinh RGB images (TODO W33).

    python scripts/plot_examples.py --output_dir ../Master-thesis/figures --png              # laptop: PRISM + real
    python scripts/plot_examples.py --families mirage prism real --output_dir results/roihu/figures   # Roihu

One figure per data family (--families), one row per type, --n_per_row random examples per row:
    prism   PRISM lenses, one row per lens_system_class of the lens catalog (single_field, binary_sie_sie,
            binary_nfw_nfw, group), then the non-lenses per nonlens_mode (central_galaxy, galaxy_pair, galaxy_group).
            Without a catalog (the Roihu .npz folders), the lens type is read from the .npz metadata key
            --prism_type_key if present, else all lenses form one row; the non-lens rows come from the non-lens
            catalog if there is one, else one row.
    mirage  mirage_lens (host + lensed arc), mirage_companion (same host + same source, unlensed), mirage_host.
            With --mirage_matched (default) the three rows show the SAME hosts, so the columns compare directly.
    real    confident COWLS lenses, calibration COWLS lenses, look-alikes, visually checked non-lenses.
A family whose data are not found (e.g. MIRAGE on the laptop) is skipped with a warning. --combined also writes one
figure with one row per source (no sub-types).

The examples are drawn with numpy's default_rng(--seed) (default 42) from the files in sorted order, so the same data
give the same figure. Each cutout: RGB with R = F444W, G = F277W, B = (F115W + F150W) / 2, the sky median subtracted per
band and a colour-preserving asinh stretch (Lupton et al. 2004; scripts/error_analysis.py::lupton_rgb, softening 2
noise sigma, white at the 99.9th percentile, per image), showing the central --crop px (default 200 px = 6"). A 1"
bar is drawn in the first column. Data paths come from datasets/sources.py (the LENSDET_* variables on Roihu).

Writes <name>_<family>.pdf (+ .png with --png) and <name>_<family>.csv (row, file, source, type) to --output_dir.
"""
import argparse
import logging
import sys
import textwrap
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import thesis_plots as tp  # noqa: E402  (sets the Agg backend)
import matplotlib.pyplot as plt  # noqa: E402
from datasets.quality import npz_scalar  # noqa: E402
from datasets.sources import (PRISM_LENS_CATALOG, PRISM_NONLENS_CATALOG, add_data_arguments,  # noqa: E402
                              mirage_samples, prism_samples_from_args, real_dirs, real_samples)
from error_analysis import load_cutout, lupton_rgb  # noqa: E402

logger = logging.getLogger("plot_examples")
FAMILIES = ("prism", "mirage", "real")
LENS_CLASS_LABELS = {"single_field": "single lens", "binary_sie_sie": "binary SIE+SIE", "binary_nfw_nfw":
                     "binary NFW+NFW", "group": "group lens"}
NONLENS_MODE_LABELS = {"central_galaxy": "central galaxy", "galaxy_pair": "galaxy pair", "galaxy_group": "group",
                       "all": "all"}


def parse_arguments(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--families", nargs="+", choices=FAMILIES, default=list(FAMILIES))
    p.add_argument("--n_per_row", type=int, default=5)
    p.add_argument("--seed", type=int, default=42, help="Seed of the random choice of examples")
    p.add_argument("--crop", type=int, default=200, help="Central N x N pixels shown (0: the whole 300 px cutout)")
    p.add_argument("--softening", type=float, default=2.0, help="Asinh softening in noise sigma")
    p.add_argument("--white_percentile", type=float, default=99.9)
    p.add_argument("--prism_type_key", default="lens_system_class",
                   help="Catalog column / .npz metadata key with the PRISM lens type")
    p.add_argument("--no_mirage_matched", dest="mirage_matched", action="store_false",
                   help="Draw the MIRAGE rows independently instead of showing the same hosts in every row")
    p.add_argument("--combined", action="store_true", help="Also one figure with one row per source")
    tp.add_output_arguments(p, "examples")
    add_data_arguments(p.add_argument_group("data (datasets/sources.py)"))
    return p.parse_args(argv)


def pick(items, n, rng):
    items = sorted(items, key=lambda s: s.path)
    if len(items) <= n:
        return items
    return [items[i] for i in sorted(rng.choice(len(items), n, replace=False))]


def catalog_column(folder, name, column):
    """{file stem: value} from a PRISM catalog in `folder` or its parent, or {} if there is none."""
    for d in (Path(folder), Path(folder).parent):
        f = d / name
        if f.is_file():
            T = pd.read_csv(f, usecols=lambda c: c in ("filename_base", column))
            if column in T:
                return dict(zip(T["filename_base"], T[column]))
    return {}


def prism_rows(args, rng):
    samples = prism_samples_from_args(args, need_groups=False)
    lenses = [s for s in samples if s.label == 1]
    nonlenses = [s for s in samples if s.label == 0]
    lens_dir = Path(args.prism_lens_dir) if args.prism_lens_dir else Path(args.prism_dir)
    nonlens_dir = Path(args.prism_nonlens_dir) if args.prism_nonlens_dir else Path(args.prism_dir)
    lens_type = catalog_column(lens_dir, PRISM_LENS_CATALOG, args.prism_type_key)
    if not lens_type and lenses and lenses[0].path.endswith(".npz"):  # Roihu: the type from the .npz metadata
        probe = pick(lenses, min(len(lenses), 400), np.random.default_rng(args.seed))
        lens_type = {Path(s.path).stem: npz_scalar(s.path, args.prism_type_key) for s in probe}
        lenses = probe if any(v is not None for v in lens_type.values()) else lenses
        lens_type = {k: v for k, v in lens_type.items() if v is not None}
    rows = []
    if lens_type:
        by = {}
        for s in lenses:
            t = lens_type.get(Path(s.path).stem)
            if t is not None:
                by.setdefault(t, []).append(s)
        order = [t for t in LENS_CLASS_LABELS if t in by] + sorted(t for t in by if t not in LENS_CLASS_LABELS)
        rows += [(f"PRISM lens:\n{LENS_CLASS_LABELS.get(t, t)}", "prism_lens", str(t), pick(by[t], args.n_per_row, rng))
                 for t in order]
    else:
        logger.warning(f"PRISM: no lens type ('{args.prism_type_key}') in a catalog or the .npz metadata; one lens row")
        rows.append(("PRISM lens", "prism_lens", "all", pick(lenses, args.n_per_row, rng)))
    mode = catalog_column(nonlens_dir, PRISM_NONLENS_CATALOG, "nonlens_mode")
    by = {}
    for s in nonlenses:
        by.setdefault(mode.get(Path(s.path).stem, "all"), []).append(s)
    order = [m for m in NONLENS_MODE_LABELS if m in by] + sorted(m for m in by if m not in NONLENS_MODE_LABELS)
    rows += [(f"PRISM non-lens:\n{NONLENS_MODE_LABELS.get(m, m)}" if m != "all" else "PRISM non-lens",
              "prism_nonlens", m, pick(by[m], args.n_per_row, rng)) for m in order]
    return rows


def mirage_rows(args, rng):
    samples = mirage_samples(args.mirage_dir)
    by = {src: [s for s in samples if s.source == src] for src in ("mirage_lens", "mirage_companion", "mirage_host")}
    if args.mirage_matched:  # the same hosts in every row
        hosts = sorted(set.intersection(*({s.group for s in v} for v in by.values() if v)))
        if hosts:
            chosen = set(hosts[i] for i in rng.choice(len(hosts), min(args.n_per_row, len(hosts)), replace=False))
            rows = []
            for src, v in by.items():
                first = {}
                for s in sorted(v, key=lambda s: s.path):  # one example per host (a host can have several)
                    if s.group in chosen and s.group not in first:
                        first[s.group] = s
                rows.append((tp.source_label(src), src, "matched", [first[h] for h in sorted(first)]))
            return rows
        logger.warning("MIRAGE: no host appears in all three sources; drawing the rows independently")
    return [(tp.source_label(src), src, "all", pick(v, args.n_per_row, rng)) for src, v in by.items() if v]


def real_rows(args, rng):
    samples = real_samples(args.real_manifest, args.cosmos_root, real_dirs(args))
    labels = {"real_lens_confident": "Real lens:\nconfident (COWLS)", "real_lens_calibration":
              "Real lens:\ncalibration (COWLS)", "lookalike": "Real non-lens:\nlook-alike",
              "real_nonlens": "Real non-lens:\nvisually checked"}
    return [(labels[src], src, "all", pick([s for s in samples if s.source == src], args.n_per_row, rng))
            for src in tp.REAL_SOURCES]


def grid_figure(rows, args):
    tp.setup_style()
    ncols = max(len(r[3]) for r in rows)
    cell = (tp.TEXT_WIDTH - 1.05) / ncols
    fig, axes = plt.subplots(len(rows), ncols, figsize=(tp.TEXT_WIDTH, cell * len(rows) + 0.05), squeeze=False,
                             gridspec_kw={"wspace": 0.04, "hspace": 0.04, "left": 1.05 / tp.TEXT_WIDTH, "right": 1,
                                          "top": 1, "bottom": 0})
    for i, (label, _, _, items) in enumerate(rows):
        for j in range(ncols):
            ax = axes[i, j]
            ax.set_xticks([]), ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_visible(j < len(items))
                sp.set_linewidth(0.4)
            if j >= len(items):
                ax.set_facecolor("none")
                continue
            x = load_cutout(items[j].path, args.crop)
            img = lupton_rgb(x[3], x[2], (x[0] + x[1]) / 2, args.softening, args.white_percentile)
            ax.imshow(img, origin="lower", interpolation="nearest")
            if j == 0:
                h, w = img.shape[:2]
                bar = 1 / tp.ARCSEC_PER_PX
                ax.plot([0.07 * w, 0.07 * w + bar], [0.08 * h] * 2, color="white", lw=1.2, solid_capstyle="butt")
                ax.text(0.07 * w + bar / 2, 0.11 * h, '1"', color="white", ha="center", va="bottom", fontsize=6.5)
        if "\n" not in label:
            label = textwrap.fill(label, 18)
        axes[i, 0].set_ylabel(label, rotation=0, ha="right", va="center", fontsize=7.5, labelpad=4)
    return fig


def main(argv=None):
    logging.basicConfig(level=logging.INFO, format="%(levelname)s - %(message)s")
    args = parse_arguments(argv)
    out = Path(args.output_dir)
    builders = {"prism": prism_rows, "mirage": mirage_rows, "real": real_rows}
    all_rows = []
    for family in args.families:
        rng = np.random.default_rng(args.seed)  # per family, so adding a family does not change the others
        try:
            rows = builders[family](args, rng)
        except (FileNotFoundError, ValueError) as e:
            logger.warning(f"{family}: skipped, data not available ({e})")
            continue
        rows = [r for r in rows if r[3]]
        if not rows:
            logger.warning(f"{family}: no images")
            continue
        all_rows += rows
        tp.save_figure(grid_figure(rows, args), out / f"{args.name}_{family}", args.png)
        pd.DataFrame([{"row": r[0].replace("\n", " "), "source": r[1], "type": r[2], "file": s.path}
                      for r in rows for s in r[3]]).to_csv(out / f"{args.name}_{family}.csv", index=False)
        logger.info(f"{family}: " + "; ".join(f"{r[0].replace(chr(10), ' ')}: {len(r[3])}" for r in rows))
    if args.combined and all_rows:
        rng = np.random.default_rng(args.seed)
        merged = {}
        for label, src, _, items in all_rows:
            merged.setdefault(src, []).extend(items)
        rows = [(tp.source_label(src), src, "all", pick(items, args.n_per_row, rng))
                for src, items in sorted(merged.items(), key=lambda kv: tp.source_sort_key(kv[0]))]
        tp.save_figure(grid_figure(rows, args), out / f"{args.name}_combined", args.png)
    if not all_rows:
        logger.error("No family could be read")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
