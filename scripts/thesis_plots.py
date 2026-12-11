"""Shared helpers for the thesis figure scripts (TODO W33): one figure style, model and source names and colours,
run discovery, the real-image subsets and the metrics.

Not a script. Imported by scripts/domain_stats.py, plot_training_curves.py, plot_score_distributions.py,
plot_examples.py, compare_models.py, plot_configurations.py and error_analysis.py.

Style: PDF via matplotlib's Agg backend, a Times-like serif (STIX, which ships with matplotlib, close to the thesis'
newtx fonts), 8-9 pt text, TrueType fonts embedded (pdf.fonttype 42), figure width = the thesis text width (142 mm,
aaltothesis.cls). Colours: the Okabe-Ito colour-blind-safe palette; every architecture also has its own marker and
line style, so no figure relies on colour alone.
"""
import json
import logging
import math
import re
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import average_precision_score, roc_auc_score  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

logger = logging.getLogger("thesis_plots")
logging.getLogger("fontTools").setLevel(logging.WARNING)  # its font-subsetting INFO lines on every PDF save

TEXT_WIDTH = 142 / 25.4  # inches: \textwidth of the thesis (aaltothesis.cls, a4paper)

# Okabe & Ito (2008) colour-blind-safe palette
OKABE_ITO = {"blue": "#0072B2", "vermillion": "#D55E00", "green": "#009E73", "pink": "#CC79A7",
             "orange": "#E69F00", "sky": "#56B4E9", "yellow": "#F0E442", "black": "#000000"}
GREY = "#6b6b6b"
LIGHT_GREY = "#d9d9d6"

MODEL_ORDER = ("lensnet", "deeplens", "efficientnet", "teglie", "gravit")
MODEL_LABELS = {"lensnet": "Baseline CNN", "deeplens": "CMU DeepLens", "efficientnet": "EfficientNet-B0",
                "teglie": "TEGLIE", "gravit": "GraViT"}
MODEL_COLORS = {"lensnet": OKABE_ITO["blue"], "deeplens": OKABE_ITO["vermillion"], "efficientnet": OKABE_ITO["green"],
                "teglie": OKABE_ITO["pink"], "gravit": OKABE_ITO["orange"]}
MODEL_MARKERS = {"lensnet": "o", "deeplens": "s", "efficientnet": "D", "teglie": "^", "gravit": "v"}
MODEL_LINESTYLES = {"lensnet": "-", "deeplens": "--", "efficientnet": ":", "teglie": "-.", "gravit": (0, (5, 1))}

# Data sources (datasets/sources.py). Lenses in warm colours, non-lenses in cool ones.
SOURCE_ORDER = ("prism_lens", "prism_nonlens", "mirage_lens", "mirage_companion", "mirage_host",
                "real_lens_confident", "real_lens_calibration", "lookalike", "real_nonlens")
SOURCE_LABELS = {"prism_lens": "PRISM lens", "prism_nonlens": "PRISM non-lens",
                 "mirage_lens": "MIRAGE lens", "mirage_companion": "MIRAGE companion (unlensed)",
                 "mirage_host": "MIRAGE bare host",
                 "real_lens_confident": "Confident lens", "real_lens_calibration": "Calibration lens",
                 "lookalike": "Look-alike", "real_nonlens": "Visually checked non-lens"}
SOURCE_COLORS = {"prism_lens": OKABE_ITO["vermillion"], "prism_nonlens": OKABE_ITO["blue"],
                 "mirage_lens": OKABE_ITO["vermillion"], "mirage_companion": OKABE_ITO["sky"],
                 "mirage_host": OKABE_ITO["blue"],
                 "real_lens_confident": OKABE_ITO["vermillion"], "real_lens_calibration": OKABE_ITO["orange"],
                 "lookalike": OKABE_ITO["blue"], "real_nonlens": OKABE_ITO["green"]}
SOURCE_LINESTYLES = {"prism_lens": "-", "prism_nonlens": "--", "mirage_lens": "-", "mirage_companion": "-.",
                     "mirage_host": "--", "real_lens_confident": "-", "real_lens_calibration": (0, (1, 1)),
                     "lookalike": "--", "real_nonlens": "-."}
REAL_SOURCES = ("real_lens_confident", "real_lens_calibration", "lookalike", "real_nonlens")

TRAIN_DATA_LABELS = {"mirage": "MIRAGE", "prism": "PRISM", "real": "Real", "real+mirage": "Real + MIRAGE",
                     "both": "Real + PRISM"}
BANDS = ("F115W", "F150W", "F277W", "F444W")  # channels 0-3
ARCSEC_PER_PX = 0.03


# --------------------------------------------------------------------------------------
# Style and output
# --------------------------------------------------------------------------------------
def setup_style():
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["STIXGeneral", "Times New Roman", "Nimbus Roman", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9, "legend.fontsize": 8,
        "xtick.labelsize": 8, "ytick.labelsize": 8,
        "axes.edgecolor": "#555555", "axes.linewidth": 0.6, "axes.titlelocation": "left",
        "axes.spines.top": False, "axes.spines.right": False,
        "xtick.color": "#333333", "ytick.color": "#333333", "xtick.major.width": 0.6, "ytick.major.width": 0.6,
        "xtick.major.size": 3, "ytick.major.size": 3, "xtick.minor.size": 1.5, "ytick.minor.size": 1.5,
        "grid.color": "#e6e5e0", "grid.linewidth": 0.5,
        "lines.linewidth": 1.3, "legend.frameon": False, "legend.handlelength": 2.2,
        "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
        "figure.dpi": 100,
    })


def add_output_arguments(parser, default_name):
    parser.add_argument("--output_dir", required=True,
                        help="Folder for the outputs (e.g. ../Master-thesis/figures); created if missing")
    parser.add_argument("--name", default=default_name, help="File name stem of the outputs")
    parser.add_argument("--png", action="store_true", help="Also write a PNG next to every PDF (for a quick look)")
    return parser


def save_figure(fig, path, png=False):
    path = Path(path).with_suffix(".pdf")
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    if png:
        fig.savefig(path.with_suffix(".png"), dpi=200)
    plt.close(fig)
    logger.info(f"Wrote {path}" + (" (+ .png)" if png else ""))
    return path


def model_label(model):
    return MODEL_LABELS.get(model, model)


def model_sort_key(model):
    return (MODEL_ORDER.index(model) if model in MODEL_ORDER else len(MODEL_ORDER), model)


def source_label(source):
    return SOURCE_LABELS.get(source, source)


def source_sort_key(source):
    return (SOURCE_ORDER.index(source) if source in SOURCE_ORDER else len(SOURCE_ORDER), source)


def tex_escape(text):
    return str(text).replace("\\", "\\textbackslash{}").replace("&", "\\&").replace("%", "\\%") \
        .replace("_", "\\_").replace("#", "\\#")


# --------------------------------------------------------------------------------------
# Runs
# --------------------------------------------------------------------------------------
def read_json(path):
    with open(path) as f:
        return json.load(f)


def _seed_from_path(run_dir):
    m = re.fullmatch(r"seed_(\d+)", run_dir.name)
    return int(m.group(1)) if m else None


RUN_MARKERS = ("test_results.json", "real_results.json", "training_history.json", "system_info.json")


def find_run_dirs(path, marker_files=RUN_MARKERS):
    """Run directories at or under `path`: directories that hold any of `marker_files`."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"{path} does not exist")
    if any((path / f).is_file() for f in marker_files):
        return [path.resolve()]
    dirs = {f.parent.resolve() for name in marker_files for f in path.rglob(name)}
    return sorted(d for d in dirs if "aggregate" not in d.parts)


def run_info(run_dir):
    """model, seed, train_data, test_region, threshold and which files a run directory has (None where unknown)."""
    run_dir = Path(run_dir)
    system = read_json(run_dir / "system_info.json") if (run_dir / "system_info.json").is_file() else {}
    test = read_json(run_dir / "test_results.json") if (run_dir / "test_results.json").is_file() else {}
    real = read_json(run_dir / "real_results.json") if (run_dir / "real_results.json").is_file() else {}
    args = system.get("arguments", {})
    model = system.get("model_name") or real.get("model_name") or \
        (run_dir.parent.name if _seed_from_path(run_dir) is not None else None)
    seed = args.get("seed", real.get("seed"))
    seed = _seed_from_path(run_dir) if seed is None else int(seed)
    threshold = real.get("threshold")
    if threshold is None and isinstance(test.get("test"), dict):
        threshold = test["test"].get("threshold")
    train_data = test.get("train_data") or system.get("train_data") or args.get("train_data") or real.get("train_data")
    held = real.get("held_out_region") or {}
    test_region = held.get("region", args.get("test_region", 0))
    return {"run_dir": str(run_dir), "model": model, "seed": seed, "train_data": train_data,
            "split_seed": test.get("split_seed", system.get("split_seed")),
            "test_region": int(test_region) if test_region is not None else 0,
            "threshold": threshold, "best_epoch": test.get("best_epoch"),
            "real_roc_auc": (real.get("overall") or {}).get("roc_auc"),
            "has_history": (run_dir / "training_history.json").is_file(),
            "has_test_predictions": (run_dir / "test_predictions.csv").is_file(),
            "has_real_predictions": (run_dir / "real_predictions.csv").is_file()}


def collect_runs(path, models=None):
    """DataFrame of run_info() for every run under `path` (runs whose model or seed is unknown are skipped)."""
    rows = []
    for d in find_run_dirs(path):
        info = run_info(d)
        if info["model"] is None or info["seed"] is None:
            logger.warning(f"{d}: cannot tell the model or seed; skipped")
            continue
        if models and info["model"] not in models:
            continue
        rows.append(info)
    runs = pd.DataFrame(rows)
    if runs.empty:
        return runs
    runs["_m"] = runs["model"].map(model_sort_key)
    runs = runs.sort_values(["_m", "seed"]).drop(columns="_m").reset_index(drop=True)
    for (model, seed), g in runs.groupby(["model", "seed"]):
        if len(g) > 1:
            logger.warning(f"{path}: {model} seed {seed} appears {len(g)} times; pass one results folder per "
                           f"experiment")
    if runs["train_data"].nunique() > 1:
        logger.warning(f"{path}: runs trained on different data {sorted(runs['train_data'].dropna().unique())}")
    return runs


def labelled_inputs(paths, labels=None):
    """[(label, path)]: --labels in order if given, else 'LABEL=path' in the argument, else the training data of the
    runs under the path (e.g. 'PRISM'), else the folder name."""
    if labels and len(labels) != len(paths):
        raise ValueError(f"--labels has {len(labels)} entries for {len(paths)} results folders")
    out = []
    for i, p in enumerate(paths):
        label = labels[i] if labels else None
        if label is None and "=" in p and not Path(p).exists():
            label, p = p.split("=", 1)
        if label is None:
            runs = collect_runs(p)
            modes = runs["train_data"].dropna().unique() if not runs.empty else []
            label = TRAIN_DATA_LABELS.get(modes[0], modes[0]) if len(modes) == 1 else Path(p).name
        out.append((label, p))
    return out


def median_seed_run(runs, key="real_roc_auc"):
    """The run with the median `key` among one model's runs (the lower middle one for an even count; ties by seed),
    as scripts/error_analysis.py picks its runs. Runs without `key` are ignored unless none has it."""
    have = runs[runs[key].notna()] if runs[key].notna().any() else runs
    have = have.sort_values([key, "seed"]) if have[key].notna().any() else have.sort_values("seed")
    return have.iloc[(len(have) - 1) // 2]


# --------------------------------------------------------------------------------------
# Predictions and the real-image subsets
# --------------------------------------------------------------------------------------
def read_manifest(path=None):
    """The real manifest indexed by file name (object id, source, tier, region)."""
    from datasets.sources import REAL_MANIFEST
    T = pd.read_csv(path or REAL_MANIFEST, dtype={"id": str, "near_regions": str}, keep_default_na=False)
    T["name"] = T["file"].map(lambda f: Path(f).name)
    if T["name"].duplicated().any():
        raise ValueError("file names in the real manifest are not unique")
    return T.set_index("name")


def read_predictions(run_dir, filename="real_predictions.csv", manifest=None):
    """A predictions CSV with `name` (file name) and, for real images, `object_id` and `region` from the manifest
    (or the CSV's own region column if it has one)."""
    P = pd.read_csv(Path(run_dir) / filename)
    P["name"] = P["file_path"].map(lambda f: Path(f).name)
    if manifest is not None and P["data_source"].isin(REAL_SOURCES).any():
        real = P["data_source"].isin(REAL_SOURCES)
        known = P["name"].isin(manifest.index)
        if (real & ~known).any():
            logger.warning(f"{run_dir}/{filename}: {int((real & ~known).sum())} real rows not in the manifest")
        P["object_id"] = P["name"].map(manifest["id"])
        if "region" not in P:
            P["region"] = P["name"].map(manifest["region"])
    return P


def subset_real(P, subset="all", test_region=0):
    """Rows of a real predictions table in a subset: 'all', 'test_region' (the run's --test_region, as
    pipelines/evaluate_real.py's held_out_region), or 'region<N>' (e.g. region0)."""
    if subset in (None, "all"):
        return P
    if subset == "test_region":
        region = test_region
    else:
        m = re.fullmatch(r"region(\d)", subset)
        if not m:
            raise ValueError(f"unknown subset {subset!r}: use all, test_region or region<N>")
        region = int(m.group(1))
    if "region" not in P or P["region"].isna().all():
        raise ValueError("the predictions have no region (no manifest match); cannot select a sky region")
    return P[P["region"] == region]


def warn_if_not_external(runs, subset):
    """Warn when real images outside the test region are scored by runs that trained on real images or MIRAGE hosts."""
    inside = sorted(m for m in runs["train_data"].dropna().unique() if m != "prism")
    if inside and subset == "all":
        logger.warning(f"Runs trained with --train_data {', '.join(inside)} saw real images (or MIRAGE hosts) of the "
                       f"training regions: only --subset test_region is an external evaluation for them")


def tier_filter(P, tier="all"):
    """'confident' / 'calibration': that lens tier + all non-lenses (real_results.json per_tier)."""
    if tier in (None, "all"):
        return P
    drop = {"confident": "real_lens_calibration", "calibration": "real_lens_confident"}[tier]
    return P[P["data_source"] != drop]


def binary_metrics(y, s, threshold=None):
    """ROC-AUC, PR-AUC (average precision, as pipelines/common.py), prevalence and, at the threshold, recall, FPR,
    specificity and precision. NaN where undefined."""
    y = np.asarray(y).astype(int)
    s = np.asarray(s, dtype=float)
    n_pos, n_neg = int(y.sum()), int(len(y) - y.sum())
    both = n_pos > 0 and n_neg > 0
    out = {"n": len(y), "lenses": n_pos, "prevalence": n_pos / len(y) if len(y) else math.nan,
           "roc_auc": float(roc_auc_score(y, s)) if both else math.nan,
           "pr_auc": float(average_precision_score(y, s)) if both else math.nan}
    if threshold is not None:
        pred = s >= threshold
        tp, fp = int((pred & (y == 1)).sum()), int((pred & (y == 0)).sum())
        out.update(recall=tp / n_pos if n_pos else math.nan, fpr=fp / n_neg if n_neg else math.nan,
                   specificity=1 - fp / n_neg if n_neg else math.nan,
                   precision=tp / (tp + fp) if tp + fp else math.nan)
    return out


def fmt_threshold(t):
    return f"{t:.3g}" if t is not None and math.isfinite(t) else "?"
