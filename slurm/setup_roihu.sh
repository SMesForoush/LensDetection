#!/bin/bash
# One-time setup on a CSC Roihu login node (TODO R26), run from the repository root of a git clone:
#
#   git clone git@github.com:SMesForoush/LensDetection.git /scratch/ituomine/COSMOS-WEB-LENS/LensDetection-git
#   cd /scratch/ituomine/COSMOS-WEB-LENS/LensDetection-git && slurm/setup_roihu.sh
#
# 1. loads the PyTorch module and shows which versions exist,
# 2. makes the project venv on top of it (--system-site-packages) with the packages the module lacks
#    (requirements-finetune.txt: timm, h5py, astropy, ...); torch itself comes from the module,
# 3. checks the imports and the data folders,
# 4. writes data_checksums_roihu.csv (real images only) and compares it with the laptop's list in git (datasets/data_checksums_laptop.csv).
# Safe to run again: an existing venv is reused and only missing packages are installed.
set -eo pipefail

[ -f slurm/roihu_env.sh ] || { echo "setup_roihu.sh: run from the repository root" >&2; exit 2; }
LENSDET_PROJECT_DIR="${LENSDET_PROJECT_DIR:-/scratch/ituomine/COSMOS-WEB-LENS}"
LENSDET_VENV="${LENSDET_VENV:-$LENSDET_PROJECT_DIR/venv-lensdet}"

echo "== PyTorch modules on this system"
module avail python-pytorch 2>&1 | grep -i pytorch || true

echo "== environment"
# shellcheck disable=SC1091
source slurm/roihu_env.sh || true
if [ ! -f "$LENSDET_VENV/bin/activate" ]; then
  echo "creating venv $LENSDET_VENV on top of $(python3 --version)"
  python3 -m venv --system-site-packages "$LENSDET_VENV"
  # shellcheck disable=SC1091
  source slurm/roihu_env.sh
fi
python3 -m pip install --upgrade-strategy only-if-needed -r requirements-finetune.txt

echo "== imports"
python3 - <<'EOF'
import sys
import astropy, h5py, numpy, pandas, sklearn, timm, torch
print("python", sys.version.split()[0], "| torch", torch.__version__, "| cuda build", torch.version.cuda,
      "| timm", timm.__version__, "| numpy", numpy.__version__, "| pandas", pandas.__version__)
print("GPU visible here:", torch.cuda.is_available(), "(a login node may have none; the jobs do)")
EOF

echo "== data"
for d in "$LENSDET_PRISM_LENS_DIR" "$LENSDET_PRISM_NONLENS_DIR" "$LENSDET_COSMOS_ROOT"; do
  if [ -d "$d" ]; then echo "ok   $d"; else echo "MISSING $d"; fi
done
echo "PRISM lens .npz files:     $(find "$LENSDET_PRISM_LENS_DIR" -maxdepth 1 -name '*.npz' 2>/dev/null | wc -l)"
echo "PRISM non-lens .npz files: $(find "$LENSDET_PRISM_NONLENS_DIR" -maxdepth 1 -name '*.npz' 2>/dev/null | wc -l)"
if [ -f "$LENSDET_MIRAGE_DIR/mirage_index.csv" ]; then
  echo "ok   $LENSDET_MIRAGE_DIR ($(($(wc -l < "$LENSDET_MIRAGE_DIR/mirage_index.csv") - 1)) MIRAGE examples)"
else
  echo "MISSING $LENSDET_MIRAGE_DIR/mirage_index.csv: python3 scripts/build_mirage_images.py --out \"$LENSDET_MIRAGE_DIR\""
fi
echo "== PRISM .npz layout (the image array the loader picks; set LENSDET_NPZ_KEY if it is the wrong one)"
python3 - <<'EOF'
import json, os, sys
from pathlib import Path
import numpy as np
import pandas as pd
sys.path.insert(0, ".")
from datasets.quality import npz_image_key, npz_metadata, npz_scalar, to_target_shape
from datasets.sources import PRISM_GROUP_KEY, PRISM_LENS_CATALOG, PRISM_NONLENS_CATALOG, _find_catalog


def flat_scalars(tree, prefix=""):
    """(dotted path, value) for every scalar in nested metadata."""
    if isinstance(tree, dict):
        for k, v in tree.items():
            yield from flat_scalars(v, f"{prefix}{k}.")
    elif isinstance(tree, (int, float, str, bool)):
        yield prefix[:-1], tree
checks = ((os.environ["LENSDET_PRISM_LENS_DIR"], PRISM_LENS_CATALOG, ("filename_base", "base_lens_id")),
          (os.environ["LENSDET_PRISM_NONLENS_DIR"], PRISM_NONLENS_CATALOG, ("filename_base", "nonlens_mode")))
for d, preferred, columns in checks:
    f = next(Path(d).glob("*.npz"), None)
    if f is None:
        print(f"no .npz in {d}"); continue
    with np.load(f) as z:
        print(f"{f}: " + ", ".join(f"{k} {z[k].dtype}{z[k].shape}" for k in z.files))
        try:
            k = npz_image_key(z, f)
            print(f"  image = '{k}' -> {to_target_shape(z[k]).shape} after cropping/padding to 4 x 300 x 300")
        except KeyError as e:
            print(f"  PROBLEM: {e}")
    meta = npz_metadata(f)
    print(f"  metadata keys: {sorted(meta) if meta else 'none or unreadable'}")
    if meta:
        print(f"  metadata: {json.dumps(meta, default=str)[:1500]}")
    catalog = _find_catalog(Path(d), preferred, columns)
    listed = ""
    if catalog is not None:
        names = set(pd.read_csv(catalog, usecols=["filename_base"]).filename_base)
        listed = " (lists this file)" if f.stem in names else " (does NOT list this file, so it is not used)"
    print(f"  catalog with {list(columns)}: {catalog or 'none in the folder or its parent'}{listed}")
    if columns[1] == "base_lens_id":
        key = PRISM_GROUP_KEY
        base = npz_scalar(f, key)
        print(f"  lens system id ('{key}', LENSDET_PRISM_GROUP_KEY) in the file: {base}")
        if base is not None:
            # The split groups by this key: show how many groups all lens files make and how large they are.
            from collections import Counter
            from concurrent.futures import ThreadPoolExecutor
            files = sorted(Path(d).glob("*.npz"))
            print(f"  reading '{key}' from all {len(files)} lens files ...", flush=True)
            with ThreadPoolExecutor(16) as pool:
                ids = list(pool.map(lambda g: npz_scalar(g, key), files))
            n_none = sum(i is None for i in ids)
            sizes = sorted(Counter(i for i in ids if i is not None).values(), reverse=True)
            if sizes:
                print(f"  {len(sizes)} groups; lenses per group: max {sizes[0]}, median {sizes[len(sizes) // 2]}, "
                      f"{sum(s == 1 for s in sizes)} groups of one; largest {sizes[:5]}")
            if n_none:
                print(f"  PROBLEM: {n_none} lens files have no '{key}'; training stops on them")
        else:
            # Metadata fields that could be the system id: values shared by several of the first lens files (the
            # variations of one system) but not by all of them.
            files = sorted(Path(d).glob("*.npz"))[:300]
            values = {}
            for g in files:
                for path, v in flat_scalars(npz_metadata(g)):
                    values.setdefault(path, []).append(v)
            cands = [(p, v) for p, v in values.items() if len(v) == len(files) and 1 < len(set(v)) < len(files)]
            print(f"  candidate system-id fields (shared by groups of files among the first {len(files)}; "
                  f"set LENSDET_PRISM_GROUP_KEY to one):")
            for p, v in sorted(cands, key=lambda c: len(set(c[1]))):
                print(f"    {p}: {len(set(v))} distinct values, e.g. {v[:4]}")
            if not cands:
                print("    none found")
            print("  PROBLEM: no lens system id yet; training stops until LENSDET_PRISM_GROUP_KEY names one")
EOF

echo "== checksums of the real images (a few minutes)"
# PRISM is left out: its .npz folders are not the laptop's .npy copy, and hashing ~36,000 large files takes hours.
python3 scripts/data_checksums.py --output data_checksums_roihu.csv --sets real manifest
echo "== compare the real images with the laptop's list (datasets/data_checksums_laptop.csv, in git)"
if python3 scripts/data_checksums.py --compare datasets/data_checksums_laptop.csv data_checksums_roihu.csv --sets real manifest; then
  echo "data: real images identical to the laptop copies"
else
  echo "data: DIFFERS from the laptop copies (see above); fix before any final run" >&2
fi
cat <<EOF

Next:
  1. If the data differ, copy the missing or different files from the laptop (rsync), then run this again.
  2. Smoke job (R26):
       MODELS="lensnet deeplens efficientnet" SEEDS=0 slurm/submit.sh results/roihu/smoke --time=0:30:00 \\
           -- --max_samples_per_class 100 --epochs 2
EOF
