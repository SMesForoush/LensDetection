"""Collect and split the lens / non-lens files used by train.py and the fine-tuning pipelines.

Data sources (real COSMOS-Web DR1 cutouts, listed in datasets/cosmos_real_manifest.csv, built by
scripts/build_real_manifest.py from the mock-lens-modeling sample lists):
    real_lens_confident    COWLS M25 + S07-S12 lenses                        label 1
    real_lens_calibration  COWLS S03-S06 lenses                              label 1
    lookalike              non-lenses that resemble the COWLS lenses         label 0
    real_nonlens           hand-checked non-lenses                           label 0
MIRAGE simulations (under --mirage_dir, made by scripts/build_mirage_images.py from mock-lens-modeling/datasets/):
    mirage_lens            a real DR1 host + a simulated lensed arc           label 1
    mirage_companion       the same host + the same source galaxy, unlensed   label 0
    mirage_host            the host cutout itself                             label 0
PRISM simulations, either in two folders (--prism_lens_dir and --prism_nonlens_dir, used on Roihu) or in one
(--prism_dir, the laptop's copy):
    prism_lens             <prism_lens_dir>/*.npz or *.npy                   label 1
                           (one folder: <prism_dir>/cosmos_lens_*.npy)
    prism_nonlens          <prism_nonlens_dir>/*.npz or *.npy                label 0
                           (one folder: <prism_dir>/cosmos_nonlens_*.npy)

Which sources train, validate and test a model is set by --train_data:
    mirage       (default) MIRAGE only. The real manifest is not read; real images are kept for the evaluation on
                 real data (`all_real_samples`), which never influences training, checkpoint or threshold choice.
                 MIRAGE hosts are real pool galaxies, so only the real images of the test region are fully external
                 (pipelines/evaluate_real.py reports them as `held_out_region`).
    prism        PRISM only (the default until MIRAGE; kept for comparisons). Every real image is external.
    real         real images only, split by sky region.
    real+mirage  real and MIRAGE images, both split by sky region.
    both         real and PRISM images, each split its own way (--include_prism is an old name for this).

Split:
    real   by sky region (0-4, from the project's DR1 tile folds): --test_region -> test, --val_region -> validation,
    MIRAGE the other three regions -> training. A training-region object within 13" of the validation or test region
           (`near_regions`) is dropped, so no training cutout shares pixels with a validation or test cutout. A MIRAGE
           example's region is its host's, so the lenses, companions and the bare host of one galaxy share a split.
    PRISM  70/15/15, grouped and stratified (simulations have no sky position). The 25 variations of one simulated
           lens system share a `base_lens_id`; they always land in the same split, so no test lens is a re-render of a
           training lens. The id comes from a lens catalog (a CSV with `filename_base` and `base_lens_id` columns,
           cosmos_lens_training_catalog.csv preferred) in the lens folder or its parent, if it lists the files, or else
           from --prism_group_key (default base_lens_id) in each lens's .npz file (an array, or a key of its JSON
           metadata). Non-lenses are independent draws, split 70/15/15 within each
           `nonlens_mode` (central galaxy / pair / group) when a non-lens catalog (cosmos_nonlens_training_catalog.csv,
           same places) gives it. The split depends only on --split_seed, so runs with different training seeds see
           the same split.

Real files are found under --cosmos_root (the manifest's `file` column), or by file name in --real_lens_dir /
--lookalike_dir / --real_nonlens_dir when those are given. A single PRISM directory may hold its .npy files directly or
in an `npy/` subdirectory. Which array of an .npz file is the image is decided in datasets/quality.py (load_array);
cutouts larger than 300 x 300 pixels (e.g. the 400-pixel non-lenses) are centre-cropped to 300 x 300.

The default locations are the laptop's. On another machine (CSC Roihu), set them once in the environment instead of
passing path arguments to every script: LENSDET_MIRAGE_DIR, LENSDET_PRISM_LENS_DIR and LENSDET_PRISM_NONLENS_DIR (or
LENSDET_PRISM_DIR), LENSDET_COSMOS_ROOT and, if the COWLS lenses are not under the cosmos root, LENSDET_REAL_LENS_DIR
(slurm/roihu_env.sh does this). Command-line arguments still win; the two PRISM folders, when set, take precedence over
--prism_dir (pass --prism_lens_dir "" --prism_nonlens_dir "" to use --prism_dir instead).

Corrupted files (unreadable, wrong shape, > 50 % NaN/inf pixels, or all zero) are dropped before splitting and
subsampling, see datasets/quality.py. `collect_from_args` and `all_real_samples` return the drop report with the samples;
the runners save it as data_quality_report.json.
"""
import os
from collections import namedtuple
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from datasets.quality import drop_corrupted, npz_scalar

# Default data locations: the laptop's, unless the environment names others (LENSDET_*, e.g. on Roihu via
# slurm/roihu_env.sh). The laptop paths are anchored at the home directory, not this file, so git worktrees of the repo
# find the same (git-ignored) data as the main checkout.
LAPTOP_REPO = Path.home() / "aalto" / "thesis" / "LensDetection"
LAPTOP_COSMOS_ROOT = str(LAPTOP_REPO / "cosmos_data")  # holds the look-alikes and hand-checked non-lenses
LAPTOP_REAL_LENS_DIR = str(LAPTOP_REPO / "mock-lens-modeling" / "real_cowls_lenses")  # COWLS lenses: not in cosmos_data
LAPTOP_PRISM_DIR = str(Path.home() / "aalto" / "thesis" / "prism" / "out" / "prism")
ROIHU_COSMOS_ROOT = "/scratch/ituomine/COSMOS-WEB-LENS/mock-lens-modeling"  # the manifest's layout, all four sources
ROIHU_PRISM_DIR = "/scratch/ituomine/COSMOS-WEB-LENS/prism_jwst_cosmosweb_v5"
ROIHU_PRISM_LENS_DIR = f"{ROIHU_PRISM_DIR}/unified_npz"  # PRISM lenses, .npz
ROIHU_PRISM_NONLENS_DIR = "/scratch/ituomine/COSMOS-WEB-LENS/prism_jwst_nonlens_8k_400px/unified_npz"  # non-lenses, .npz
LAPTOP_MIRAGE_DIR = str(Path.home() / "aalto" / "thesis" / "mirage" / "mirage_v1_1")  # scripts/build_mirage_images.py --out
_ENV_COSMOS_ROOT = os.environ.get("LENSDET_COSMOS_ROOT")
COSMOS_ROOT = _ENV_COSMOS_ROOT or LAPTOP_COSMOS_ROOT
# Lenses come from their own folder on the laptop; a cosmos root from the environment holds them itself.
REAL_LENS_DIR = os.environ.get("LENSDET_REAL_LENS_DIR") or (None if _ENV_COSMOS_ROOT else LAPTOP_REAL_LENS_DIR)
PRISM_DIR = os.environ.get("LENSDET_PRISM_DIR") or LAPTOP_PRISM_DIR
PRISM_LENS_DIR = os.environ.get("LENSDET_PRISM_LENS_DIR") or None  # unset on the laptop: --prism_dir is used
PRISM_NONLENS_DIR = os.environ.get("LENSDET_PRISM_NONLENS_DIR") or None
PRISM_LENS_CATALOG = "cosmos_lens_training_catalog.csv"
PRISM_NONLENS_CATALOG = "cosmos_nonlens_training_catalog.csv"
# Key of a PRISM .npz file's metadata (or array) holding the id of the simulated lens system, when no catalog lists it
PRISM_GROUP_KEY = os.environ.get("LENSDET_PRISM_GROUP_KEY") or "base_lens_id"
MIRAGE_DIR = os.environ.get("LENSDET_MIRAGE_DIR") or LAPTOP_MIRAGE_DIR
MIRAGE_INDEX = "mirage_index.csv"
MIRAGE_SOURCES = ("mirage_lens", "mirage_companion", "mirage_host")
REAL_MANIFEST = Path(__file__).resolve().parent / "cosmos_real_manifest.csv"
REAL_SOURCES = ("real_lens_confident", "real_lens_calibration", "lookalike", "real_nonlens")
DIR_ARG = {"real_lens_confident": "real_lens_dir", "real_lens_calibration": "real_lens_dir",
           "lookalike": "lookalike_dir", "real_nonlens": "real_nonlens_dir"}

PRISM_FRACTIONS = (0.70, 0.15, 0.15)  # train / val / test
# --train_data mode -> the data it reads. 'both' (= real + PRISM) keeps its old name.
MODE_DATA = {"mirage": {"mirage"}, "prism": {"prism"}, "real": {"real"}, "real+mirage": {"real", "mirage"},
             "both": {"real", "prism"}}
TRAIN_DATA_MODES = tuple(MODE_DATA)
DEFAULT_TRAIN_DATA = "mirage"
PREVIOUS_DEFAULT = "prism"  # the default until MIRAGE was added

# region: sky region 0-4 for real and MIRAGE images, -1 for PRISM; near_regions: other regions within 13"
# group: PRISM split unit (lens: base system, non-lens: the file itself), MIRAGE host id; stratum: PRISM split stratum
Sample = namedtuple("Sample", "path label source region near_regions group stratum", defaults=("", ""))


def add_real_data_arguments(parser):
    """Where the real images are: shared by add_data_arguments and pipelines/evaluate_real.py."""
    parser.add_argument("--cosmos_root", default=COSMOS_ROOT,
                        help="Root that the manifest's file paths are relative to (default: $LENSDET_COSMOS_ROOT, "
                             "else the laptop's cosmos_data)")
    parser.add_argument("--real_manifest", default=str(REAL_MANIFEST),
                        help="CSV of the real images (scripts/build_real_manifest.py)")
    parser.add_argument("--real_lens_dir",
                        help="Folder of the COWLS lens cutouts (overrides --cosmos_root for lenses). Default: "
                             "$LENSDET_REAL_LENS_DIR, else on the laptop mock-lens-modeling/real_cowls_lenses; either "
                             "only while --cosmos_root is the default")
    parser.add_argument("--lookalike_dir", help="Folder of the look-alike cutouts (overrides --cosmos_root)")
    parser.add_argument("--real_nonlens_dir", help="Folder of the hand-checked non-lens cutouts (overrides --cosmos_root)")
    return parser


def add_data_arguments(parser):
    """Data arguments shared by train.py and pipelines/."""
    add_real_data_arguments(parser)
    parser.add_argument("--train_data", choices=TRAIN_DATA_MODES,
                        help="Data that trains, validates and tests the model: 'mirage' (MIRAGE simulations only, "
                             "split by sky region; the real images are left for evaluation), 'prism' (PRISM "
                             "simulations only), 'real' (real images split by sky region), 'real+mirage', or 'both' "
                             f"(real + PRISM). Default: {DEFAULT_TRAIN_DATA} ('both' with the old --include_prism flag)")
    parser.add_argument("--val_region", type=int, default=4,
                        help="Sky region (0-4) of the real / MIRAGE validation set (unused with --train_data prism)")
    parser.add_argument("--test_region", type=int, default=0,
                        help="Sky region (0-4) of the real / MIRAGE test set (unused with --train_data prism)")
    parser.add_argument("--include_prism", action="store_true",
                        help="Deprecated: same as --train_data both")
    parser.add_argument("--prism_dir", "--mock_data_dir", dest="prism_dir", default=PRISM_DIR,
                        help="Directory with cosmos_lens_*.npy / cosmos_nonlens_*.npy and the PRISM catalogs "
                             "(default: $LENSDET_PRISM_DIR, else the laptop's copy). Unused when --prism_lens_dir "
                             "and --prism_nonlens_dir are set")
    parser.add_argument("--prism_lens_dir", default=PRISM_LENS_DIR,
                        help="Folder of the PRISM lenses (*.npz or *.npy, all label 1), with --prism_nonlens_dir "
                             "instead of --prism_dir (default: $LENSDET_PRISM_LENS_DIR; on Roihu "
                             f"{ROIHU_PRISM_LENS_DIR})")
    parser.add_argument("--prism_group_key", default=PRISM_GROUP_KEY,
                        help="Metadata key (or array name) in the PRISM lens .npz files that holds the simulated lens "
                             "system's id, so its variations stay in one split; 'a.b' for a nested key (default: "
                             "$LENSDET_PRISM_GROUP_KEY, else base_lens_id). Used when no catalog lists the files")
    parser.add_argument("--prism_nonlens_dir", default=PRISM_NONLENS_DIR,
                        help="Folder of the PRISM non-lenses (*.npz or *.npy, all label 0), with --prism_lens_dir "
                             "(default: $LENSDET_PRISM_NONLENS_DIR; on Roihu "
                             f"{ROIHU_PRISM_NONLENS_DIR})")
    parser.add_argument("--mirage_dir", default=MIRAGE_DIR,
                        help=f"Folder made by scripts/build_mirage_images.py ({MIRAGE_INDEX} + images) "
                             "(default: $LENSDET_MIRAGE_DIR, else the laptop's copy)")
    parser.add_argument("--split_seed", type=int, default=42,
                        help="Seed of the PRISM train/val/test split; keep it fixed when repeating runs with other --seed values")
    parser.add_argument("--max_samples_per_class", type=int, help="Max samples per data source for balancing")
    return parser


def resolve_train_data(args, logger=None):
    """Fill in args.train_data (None = not given on the command line) and return it.

    The default changed from real data (+ PRISM with --include_prism) to PRISM only, then to MIRAGE only. Old command
    lines keep their meaning only if they pass --train_data, so the default is announced loudly in the log."""
    if args.train_data is None:
        args.train_data = "both" if args.include_prism else DEFAULT_TRAIN_DATA
        if logger:
            if args.include_prism:
                logger.warning("--include_prism is deprecated; using --train_data both")
            else:
                logger.warning(f"--train_data not given: using '{DEFAULT_TRAIN_DATA}' (train, validate and test on "
                               f"MIRAGE only, split by sky region). Until this change the default was "
                               f"'{PREVIOUS_DEFAULT}'; pass --train_data {PREVIOUS_DEFAULT} for the old behaviour.")
    elif args.include_prism and args.train_data != "both":
        raise ValueError(f"--include_prism contradicts --train_data {args.train_data}; use --train_data both")
    return args.train_data


def uses_real(train_data):
    return "real" in MODE_DATA[train_data]


def uses_prism(train_data):
    return "prism" in MODE_DATA[train_data]


def uses_mirage(train_data):
    return "mirage" in MODE_DATA.get(train_data, ())


def real_dirs(args):
    """{source: folder} from the --real_lens_dir / --lookalike_dir / --real_nonlens_dir overrides.
    With the default --cosmos_root, the lenses come from REAL_LENS_DIR (if set) unless --real_lens_dir is given;
    a --cosmos_root of your own (e.g. Roihu's full mock-lens-modeling) is used for the lenses too."""
    dirs = {s: getattr(args, DIR_ARG[s]) for s in REAL_SOURCES}
    if not args.real_lens_dir and REAL_LENS_DIR and args.cosmos_root == COSMOS_ROOT:
        dirs["real_lens_confident"] = dirs["real_lens_calibration"] = REAL_LENS_DIR
    return dirs


def all_real_samples(args, logger=None):
    """Every usable real image in the manifest, unsplit and unsubsampled (for the external evaluation on real data).
    Returns (samples, quality_report); corrupted files are dropped (datasets/quality.py)."""
    samples = real_samples(args.real_manifest, args.cosmos_root, real_dirs(args), logger)
    samples, report = drop_corrupted(samples, logger=logger)
    if logger:
        counts = pd.Series([s.source for s in samples]).value_counts().to_dict()
        logger.info(f"Real images: {len(samples)} ({sum(s.label for s in samples)} lenses) {counts}")
    return samples, report


def real_samples(manifest, cosmos_root, dirs=None, logger=None):
    """Real images from the manifest. dirs: {source: folder} overrides cosmos_root for that source."""
    T = pd.read_csv(manifest, dtype={"id": str, "near_regions": str}, keep_default_na=False)
    unknown = set(T.source) - set(REAL_SOURCES)
    if unknown:
        raise ValueError(f"{manifest}: unknown sources {sorted(unknown)}")
    dirs = dirs or {}
    paths = [str(Path(dirs[s]) / Path(f).name) if dirs.get(s) else str(Path(cosmos_root) / f) for s, f in zip(T.source, T.file)]
    missing = [p for p in paths if not Path(p).is_file()]
    if missing:
        raise FileNotFoundError(f"{len(missing)} of {len(paths)} real images not found, e.g. {missing[:3]} "
                                f"(set --cosmos_root, or --real_lens_dir / --lookalike_dir / --real_nonlens_dir)")
    return [Sample(p, int(y), s, int(r), str(n)) for p, y, s, r, n in zip(paths, T.label, T.source, T.region, T.near_regions)]


def prism_samples_from_args(args, need_groups=True):
    """PRISM samples from --prism_lens_dir + --prism_nonlens_dir when both are set, else from --prism_dir.
    need_groups=False skips looking up each lens's base system (for file lists, e.g. checksums, not for splitting)."""
    lens_dir, nonlens_dir = getattr(args, "prism_lens_dir", None), getattr(args, "prism_nonlens_dir", None)
    if bool(lens_dir) != bool(nonlens_dir):
        raise ValueError("Give both --prism_lens_dir and --prism_nonlens_dir, or neither (then --prism_dir is used)")
    if lens_dir:
        return prism_folder_samples(lens_dir, nonlens_dir, getattr(args, "prism_group_key", None) or PRISM_GROUP_KEY,
                                    need_groups)
    return prism_samples(args.prism_dir)


def prism_data_dirs(args):
    """The folders the PRISM data come from, for logs and checksum lists."""
    if getattr(args, "prism_lens_dir", None) and getattr(args, "prism_nonlens_dir", None):
        return [args.prism_lens_dir, args.prism_nonlens_dir]
    return [args.prism_dir]


def _find_catalog(folder, preferred, columns):
    """A CSV with the given columns in `folder` or its parent: `preferred` if it qualifies, else the only other one."""
    found = []
    for d in (folder, folder.parent):
        candidates = [d / preferred] + sorted(p for p in d.glob("*.csv") if p.name != preferred)
        for c in candidates:
            if c.is_file() and set(columns) <= set(pd.read_csv(c, nrows=0).columns):
                if c.name == preferred:
                    return c
                found.append(c)
        if found:
            break
    if len(found) > 1:
        raise ValueError(f"Several catalogs with columns {list(columns)} near {folder}: {[str(c) for c in found]}")
    return found[0] if found else None


def _cutout_files(folder, source):
    files = sorted(folder.glob("*.npz")) or sorted(folder.glob("*.npy"))
    if not files:
        raise FileNotFoundError(f"{source}: no .npz or .npy files in {folder}")
    return files


def prism_folder_samples(lens_dir, nonlens_dir, group_key=PRISM_GROUP_KEY, need_groups=True):
    """PRISM lenses and non-lenses from two folders, every .npz (or, if none, .npy) file in each.

    A lens's base system comes from a lens catalog (filename_base -> base_lens_id) in the lens folder or its parent
    that lists the lens files, or else from `group_key` in its .npz file: an array of that name, or that key of its
    JSON metadata (`a.b` for a nested key; a plain name is found at any depth). A lens with neither is an error,
    because the split could then put re-renders of one system in both training and test. The non-lens stratum
    (nonlens_mode) comes from a non-lens catalog in the same places, if there is one.
    need_groups=False lists the files without looking up base systems (every lens is then its own group)."""
    lens_dir, nonlens_dir = Path(lens_dir), Path(nonlens_dir)
    for d in (lens_dir, nonlens_dir):
        if not d.is_dir():
            raise FileNotFoundError(f"PRISM directory {d} not found")
    lens_files = _cutout_files(lens_dir, "prism_lens")
    nonlens_files = _cutout_files(nonlens_dir, "prism_nonlens")
    base_of, note = {}, f"no lens catalog in {lens_dir} or its parent"
    if need_groups:
        lens_cat = _find_catalog(lens_dir, PRISM_LENS_CATALOG, ("filename_base", "base_lens_id"))
        if lens_cat:
            cat = dict(pd.read_csv(lens_cat, usecols=["filename_base", "base_lens_id"]).itertuples(index=False))
            if any(f.stem in cat for f in lens_files):
                base_of = {k: v for k, v in cat.items() if pd.notna(v)}
            else:  # e.g. the older .npy catalog (cosmos_lens_000000, ...) next to the new .npz folder
                note = f"{lens_cat} lists none of these files (it has e.g. {next(iter(cat), '-')})"
        missing = [f for f in lens_files if f.stem not in base_of and f.suffix == ".npz"]
        if missing:
            with ThreadPoolExecutor(min(16, os.cpu_count() or 1)) as pool:
                base_of.update(zip((f.stem for f in missing), pool.map(lambda f: npz_scalar(f, group_key), missing)))
    nonlens_cat = _find_catalog(nonlens_dir, PRISM_NONLENS_CATALOG, ("filename_base", "nonlens_mode"))
    mode_of = dict(pd.read_csv(nonlens_cat, usecols=["filename_base", "nonlens_mode"]).itertuples(index=False)) if nonlens_cat else {}
    out = []
    for f in lens_files:
        if not need_groups:
            out.append(Sample(str(f), 1, "prism_lens", -1, "", f.stem, "lens"))
            continue
        base = base_of.get(f.stem)
        if base is None:
            raise ValueError(f"{f.name}: base lens system unknown ({note}, and no '{group_key}' in the file or its "
                             f"metadata). Set --prism_group_key / LENSDET_PRISM_GROUP_KEY to the metadata key that "
                             f"holds the simulated system's id (slurm/setup_roihu.sh lists candidates); without it, "
                             f"variations of one system could land in different splits")
        out.append(Sample(str(f), 1, "prism_lens", -1, "", f"base{base}", "lens"))
    for f in nonlens_files:
        out.append(Sample(str(f), 0, "prism_nonlens", -1, "", f.stem, f"nonlens_{mode_of.get(f.stem, 'all')}"))
    return out


def prism_samples(prism_dir):
    """PRISM lenses and non-lenses from one folder (the laptop's copy): cosmos_lens_*.npy and cosmos_nonlens_*.npy."""
    if not prism_dir:
        raise ValueError("PRISM data needs --prism_dir (or use --train_data real)")
    data_dir = Path(prism_dir)
    if not data_dir.is_dir():
        raise FileNotFoundError(f"PRISM directory {data_dir} not found")
    search_dir = data_dir / "npy" if (data_dir / "npy").is_dir() else data_dir
    lens_cat = data_dir / PRISM_LENS_CATALOG
    if not lens_cat.is_file():
        raise FileNotFoundError(f"{lens_cat} not found: the PRISM split needs each lens's base_lens_id so that variations "
                                f"of one simulated system stay in the same split")
    base_of = dict(pd.read_csv(lens_cat, usecols=["filename_base", "base_lens_id"]).itertuples(index=False))
    nonlens_cat = data_dir / PRISM_NONLENS_CATALOG
    mode_of = {}
    if nonlens_cat.is_file():
        C = pd.read_csv(nonlens_cat)
        if "nonlens_mode" in C:
            mode_of = dict(zip(C.filename_base, C.nonlens_mode))
    out = []
    for label, pattern, source in ((1, "cosmos_lens_*.npy", "prism_lens"), (0, "cosmos_nonlens_*.npy", "prism_nonlens")):
        files = sorted(search_dir.glob(pattern))
        if not files:
            raise FileNotFoundError(f"{source}: no files matching '{pattern}' in {search_dir}")
        for f in files:
            if label:
                if f.stem not in base_of:
                    raise ValueError(f"{f.name} is not in {lens_cat.name}, so its base lens system is unknown")
                out.append(Sample(str(f), 1, source, -1, "", f"base{int(base_of[f.stem])}", "lens"))
            else:
                out.append(Sample(str(f), 0, source, -1, "", f.stem, f"nonlens_{mode_of.get(f.stem, 'all')}"))
    return out


def mirage_samples(mirage_dir):
    """MIRAGE examples from <mirage_dir>/mirage_index.csv (scripts/build_mirage_images.py), with their hosts' sky regions."""
    if not mirage_dir:
        raise ValueError("MIRAGE data needs --mirage_dir (made by scripts/build_mirage_images.py)")
    data_dir = Path(mirage_dir)
    index = data_dir / MIRAGE_INDEX
    if not index.is_file():
        raise FileNotFoundError(f"{index} not found: build the MIRAGE images first, "
                                f"python scripts/build_mirage_images.py --out {data_dir}")
    T = pd.read_csv(index, dtype={"host_id": str, "near_regions": str, "item": str}, keep_default_na=False)
    unknown = set(T.source) - set(MIRAGE_SOURCES)
    if unknown:
        raise ValueError(f"{index}: unknown sources {sorted(unknown)}")
    paths = [str(data_dir / f) for f in T.file]
    missing = [p for p in paths if not Path(p).is_file()]
    if missing:
        raise FileNotFoundError(f"{len(missing)} of {len(paths)} MIRAGE images not found (or broken symlinks), "
                                f"e.g. {missing[:3]}")
    return [Sample(p, int(y), s, int(r), str(n), f"host{h}", k)
            for p, y, s, r, n, h, k in zip(paths, T.label, T.source, T.region, T.near_regions, T.host_id, T.kind)]


def grouped_split(samples, seed, fractions=PRISM_FRACTIONS):
    """Split samples into train/val/test so that every `group` lands in one split, with each `stratum` divided in the
    given fractions (counted in groups). Deterministic for a given seed."""
    rng = np.random.default_rng(seed)
    parts = ([], [], [])
    for stratum in sorted({s.stratum for s in samples}):
        members = [s for s in samples if s.stratum == stratum]
        groups = sorted({s.group for s in members})
        rng.shuffle(groups)
        n_tr = round(fractions[0] * len(groups))
        n_va = round(fractions[1] * len(groups))
        where = {g: 0 if i < n_tr else 1 if i < n_tr + n_va else 2 for i, g in enumerate(groups)}
        for s in members:
            parts[where[s.group]].append(s)
    return parts


def collect_from_args(args, logger=None):
    """Every usable sample of the sources that --train_data selects, at most --max_samples_per_class per source.
    Without real data in --train_data the real manifest is not read. Corrupted files are dropped before subsampling
    (datasets/quality.py). Returns (samples, quality_report)."""
    mode = resolve_train_data(args, logger)
    samples = []
    if uses_real(mode):
        samples += real_samples(args.real_manifest, args.cosmos_root, real_dirs(args), logger)
    if uses_mirage(mode):
        samples += mirage_samples(args.mirage_dir)
    if uses_prism(mode):
        samples += prism_samples_from_args(args)
        if logger:
            logger.info(f"PRISM data: {', '.join(prism_data_dirs(args))}")
    if logger:
        logger.info("Checking files for corruption:")
    samples, report = drop_corrupted(samples, logger=logger)
    by_source = {}
    for s in samples:
        by_source.setdefault(s.source, []).append(s)
    out = []
    for source, group in by_source.items():
        if args.max_samples_per_class and len(group) > args.max_samples_per_class:
            keep = np.random.choice(len(group), args.max_samples_per_class, replace=False)
            group = [group[i] for i in sorted(keep)]
        out += group
        if logger:
            logger.info(f"  {source}: {len(group)} samples")
    n_lens = sum(s.label for s in out)
    if logger:
        logger.info(f"Total: {len(out)} files, lenses: {n_lens}, non-lenses: {len(out) - n_lens} (--train_data {mode})")
    return out, report


def split_samples(samples, val_region, test_region, seed, logger=None):
    """Real and MIRAGE images by sky region, PRISM images 70/15/15 grouped by base lens system (seed = the PRISM split
    seed). The regions only matter when there are real or MIRAGE images; for PRISM-only samples they are ignored.
    Returns {'train'|'val'|'test': (paths, labels, sources)}."""
    has_regions = any(s.region >= 0 for s in samples)
    if has_regions and (val_region == test_region or not {val_region, test_region} <= set(range(5))):
        raise ValueError(f"--val_region and --test_region must be two different regions in 0-4, got {val_region}, {test_region}")
    parts = {"train": [], "val": [], "test": []}
    dropped = 0
    for s in samples:
        if s.region < 0:
            continue
        if s.region == test_region:
            parts["test"].append(s)
        elif s.region == val_region:
            parts["val"].append(s)
        elif {str(val_region), str(test_region)} & set(s.near_regions.split(";")):
            dropped += 1
        else:
            parts["train"].append(s)
    prism = [s for s in samples if s.region < 0]
    if prism:
        tr, va, te = grouped_split(prism, seed)
        groups = [{s.group for s in part} for part in (tr, va, te)]
        if groups[0] & groups[1] or groups[0] & groups[2] or groups[1] & groups[2]:
            raise ValueError("A PRISM lens system appears in more than one split!")
        parts["train"] += tr; parts["val"] += va; parts["test"] += te
        if logger:
            n_base = [len({s.group for s in part if s.label}) for part in (tr, va, te)]
            logger.info(f"  PRISM: split seed {seed}, lens base systems train/val/test = {n_base[0]}/{n_base[1]}/{n_base[2]}")
    splits = {k: ([s.path for s in v], [s.label for s in v], [s.source for s in v]) for k, v in parts.items()}
    tr_p, va_p, te_p = (set(splits[k][0]) for k in ("train", "val", "test"))
    if tr_p & va_p or tr_p & te_p or va_p & te_p:
        raise ValueError("Data leak detected between splits!")
    for name, (_, y, _) in splits.items():
        if 0 < sum(y) < len(y):
            continue
        raise ValueError(f"The {name} split needs both classes, found {sum(y)} lenses and {len(y) - sum(y)} non-lenses")
    if logger:
        if has_regions:
            kinds = " and ".join(k for k, has in (("real", any(s.region >= 0 and s.source in REAL_SOURCES for s in samples)),
                                                  ("MIRAGE", any(s.source in MIRAGE_SOURCES for s in samples))) if has)
            logger.info(f"  {kinds} images: test = region {test_region}, validation = region {val_region}, training = "
                        f"the other regions; {dropped} training-region images within 13\" of the validation/test "
                        f"regions dropped")
        else:
            logger.info("  no real or MIRAGE images: --val_region / --test_region unused")
        for name, (p, y, src) in splits.items():
            counts = pd.Series(src).value_counts().to_dict()
            logger.info(f"  {name:5s}: {len(p)} samples - lens: {sum(y)}, non-lens: {len(y) - sum(y)} {counts}")
    return splits
