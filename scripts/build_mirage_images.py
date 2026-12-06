#!/usr/bin/env python3
"""Make the MIRAGE simulations of mock-lens-modeling readable by the pipelines: one (4, 300, 300) .npy file per example
plus an index with each example's label and sky region (read by datasets/sources.py, --train_data mirage).

    python scripts/build_mirage_images.py --out /scratch/ituomine/COSMOS-WEB-LENS/lensdet_mirage/mirage_v1_1
    python scripts/build_mirage_images.py --dataset mirage_combined --out .../lensdet_mirage/mirage_combined
    python scripts/build_mirage_images.py --out /tmp/mirage_smoke --limit 50          # a small subset, for a smoke test

MIRAGE (mock-lens-modeling/datasets/README.md) = real COSMOS-Web DR1 galaxies (the hosts, unchanged) with the light of
a simulated, lensed background galaxy (a layer) added. Every example is a row of <dataset>/training_rows.csv:
    lens        host + lensed layer                          label 1   -> source mirage_lens
    companion   host + the same source galaxy, not lensed    label 0   -> source mirage_companion
    host        the host cutout itself                       label 0   -> source mirage_host
The image of a lens or companion is
    image = float32(float64(host cutout) + layer placed at rows/columns 50-250)
A host row is the cutout itself and is written as a symlink to it (no copy).
This is the dataset's own recipe (datasets/README.md of mock-lens-modeling, used by its load_mirage.py) except for one
thing: that recipe sets the host's NaN/inf pixels to 0 first (nan_to_num), while its host rows keep them. Here the
NaN/inf pixels are kept in every kind, so the pipelines inpaint them the same way in a lens, a companion, the bare host
and a real cutout (datasets/base.py). Otherwise "zeros where the cutout has no data" would mark an injected example and
a detector could learn it. For a host without NaN/inf pixels both recipes give the same bytes.

Disk: a composed image is 1.4 MB. Where the dataset already holds ready-made images (mirage_v1_1/images/lens|nonlens/
<item>.npy) and the host has no NaN/inf pixels, they are symlinked instead of written again, after checking on
--verify of them that they equal a fresh composition (byte for byte); --no_reuse composes every image. The
mock-lens-modeling folder is only read.

Writes to --out (refuses a folder that already has an index):
    lens/<item>.npy, companion/<item>.npy, host/host_<host_id>.npy   images or symlinks
    mirage_index.csv   item, kind, label, source, host_id, region, near_regions, file (relative to --out),
                       dataset (v1 / v1_1 for mirage_combined), host_stratum, host_tile
    build_info.json    the dataset, paths, counts, how many images were composed / linked, the verification
The sky region (0-4) and near_regions (other regions with an object within 13") come from training_rows.csv; the
pipelines split MIRAGE by region exactly as the real images (datasets/sources.py::split_samples), so no host of a
training example is in, or within 13" of, the validation or test region.
"""
import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from datasets.sources import COSMOS_ROOT, ROIHU_COSMOS_ROOT  # noqa: E402

DATASETS = ("mirage_v1_1", "mirage_v1", "mirage_combined")
KINDS = {"lens": (1, "mirage_lens"), "companion": (0, "mirage_companion"), "host": (0, "mirage_host")}
OFF, BOX, N = 50, 200, 300  # a layer (4, 200, 200) sits at rows/columns 50-250 of the (4, 300, 300) host cutout


def default_root():
    """The mock-lens-modeling folder with datasets/ in it: $LENSDET_MIRAGE_ROOT, else the cosmos root if it has the
    datasets (Roihu), else Roihu's path (the laptop copy has no datasets/)."""
    if os.environ.get("LENSDET_MIRAGE_ROOT"):
        return os.environ["LENSDET_MIRAGE_ROOT"]
    if (Path(COSMOS_ROOT) / "datasets").is_dir():
        return COSMOS_ROOT
    return ROIHU_COSMOS_ROOT


def parse_arguments(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--root", default=default_root(),
                   help="The mock-lens-modeling folder (holds datasets/ and inputs/); $LENSDET_MIRAGE_ROOT overrides")
    p.add_argument("--dataset", choices=DATASETS, default="mirage_v1_1",
                   help="Which MIRAGE dataset (mirage_v1_1 is the collaborators' recommended default)")
    p.add_argument("--out", required=True, help="Output folder (becomes --mirage_dir of the pipelines)")
    p.add_argument("--limit", type=int,
                   help="Only this many examples per kind (random, --seed), for smoke tests; hosts of the chosen "
                        "lenses and companions are kept with them where they are in the table")
    p.add_argument("--seed", type=int, default=0, help="Seed of the --limit subset")
    p.add_argument("--no_reuse", action="store_true", help="Compose every image, even where ready-made ones exist")
    p.add_argument("--verify", type=int, default=20,
                   help="How many ready-made images to compare with a fresh composition before reusing them")
    return p.parse_args(argv)


def regions_text(value):
    """near_regions as '1;3' (sorted ints), whatever the table holds ('', '3', '3.0', '1;3', nan)."""
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return ""
    tokens = [t for t in str(value).replace(",", ";").split(";") if t.strip() not in ("", "nan")]
    return ";".join(str(r) for r in sorted({int(float(t)) for t in tokens}))


def compose(host_path, layer_path):
    """host + layer; the host's NaN/inf pixels stay NaN/inf (see the module docstring)."""
    host = np.load(host_path).astype(np.float64)
    layer = np.load(layer_path)
    if host.shape != (4, N, N) or layer.shape != (4, BOX, BOX):
        raise ValueError(f"unexpected shapes: host {host_path} {host.shape}, layer {layer_path} {layer.shape}")
    host[:, OFF:OFF + BOX, OFF:OFF + BOX] += layer
    return host.astype(np.float32)


def ready_made(dataset_dir, kind, item):
    """The dataset's own composed image of a lens or companion, if it has one."""
    sub = "lens" if kind == "lens" else "nonlens"
    path = dataset_dir / "images" / sub / f"{item}.npy"
    return path if path.is_file() else None


def host_is_finite(path, _cache={}):
    if path not in _cache:
        _cache[path] = bool(np.isfinite(np.load(path, mmap_mode="r")).all())
    return _cache[path]


def link(target, link_path):
    link_path.parent.mkdir(parents=True, exist_ok=True)
    if link_path.is_symlink() or link_path.exists():
        link_path.unlink()
    os.symlink(os.path.abspath(target), link_path)


def main(argv=None):
    a = parse_arguments(argv)
    root = Path(a.root)
    dataset_dir = root / "datasets" / a.dataset
    rows_csv = dataset_dir / "training_rows.csv"
    if not rows_csv.is_file():
        sys.exit(f"{rows_csv} not found (set --root to the mock-lens-modeling folder that holds datasets/)")
    out = Path(a.out)
    if (out / "mirage_index.csv").exists():
        sys.exit(f"{out} already has a mirage_index.csv; choose a new --out")

    T = pd.read_csv(rows_csv, dtype={"host_id": str, "item": str}, keep_default_na=False, low_memory=False)
    unknown = set(T.kind) - set(KINDS)
    if unknown:
        sys.exit(f"{rows_csv}: unknown kinds {sorted(unknown)}")
    for kind, (label, _) in KINDS.items():
        if "label" in T and not (T.loc[T.kind == kind, "label"].astype(int) == label).all():
            sys.exit(f"{rows_csv}: a '{kind}' row has a label other than {label}")
    if a.limit:
        rng = np.random.default_rng(a.seed)
        keep = [g.iloc[np.sort(rng.choice(len(g), min(a.limit, len(g)), replace=False))]
                for kind, g in T[T.kind != "host"].groupby("kind")]
        chosen = pd.concat(keep)
        hosts = T[(T.kind == "host") & T.host_id.isin(set(chosen.host_id))]
        T = pd.concat([chosen, hosts.iloc[:a.limit]], ignore_index=True)
    T["region"] = pd.to_numeric(T.region, errors="raise").astype(int)
    if not T.region.between(0, 4).all():
        sys.exit(f"{rows_csv}: regions outside 0-4: {sorted(set(T.region) - set(range(5)))}")
    T["near_regions"] = T.near_regions.map(regions_text)

    # Reuse the dataset's own images only after checking that they are exactly the recipe above.
    reuse = not a.no_reuse and (dataset_dir / "images").is_dir()
    verification = None
    if reuse:
        injected = T[T.kind != "host"]
        found = [(r, p) for r in injected.itertuples()
                 if (p := ready_made(dataset_dir, r.kind, r.item)) and host_is_finite(root / r.host_file)]
        rng = np.random.default_rng(a.seed)
        sample = [found[i] for i in rng.choice(len(found), min(a.verify, len(found)), replace=False)] if found else []
        mismatched = [str(p) for r, p in sample
                      if not np.array_equal(np.load(p), compose(root / r.host_file, dataset_dir / r.layer_file))]
        verification = {"ready_made_usable": len(found), "of_injected": len(injected), "checked": len(sample),
                        "mismatched": mismatched}
        print(f"Ready-made images usable (host without NaN/inf): {len(found)} of {len(injected)} lenses/companions; "
              f"{len(sample)} checked, {len(mismatched)} differ from a fresh composition")
        if mismatched:
            print("  -> not reusing them; composing every image", file=sys.stderr)
            reuse = False

    out.mkdir(parents=True, exist_ok=True)
    index, counts = [], {"composed": 0, "linked_ready_made": 0, "linked_host": 0}
    for i, r in enumerate(T.itertuples()):
        label, source = KINDS[r.kind]
        if r.kind == "host":
            rel = Path("host") / f"host_{r.host_id}.npy"
            if not (root / r.host_file).is_file():
                sys.exit(f"host cutout {root / r.host_file} not found")
            link(root / r.host_file, out / rel)
            counts["linked_host"] += 1
        else:
            rel = Path(r.kind) / f"{r.item}.npy"
            made = ready_made(dataset_dir, r.kind, r.item) if reuse and host_is_finite(root / r.host_file) else None
            if made:
                link(made, out / rel)
                counts["linked_ready_made"] += 1
            else:
                (out / rel).parent.mkdir(parents=True, exist_ok=True)
                np.save(out / rel, compose(root / r.host_file, dataset_dir / r.layer_file))
                counts["composed"] += 1
        index.append({"item": r.item, "kind": r.kind, "label": label, "source": source, "host_id": r.host_id,
                      "region": r.region, "near_regions": r.near_regions, "file": str(rel),
                      "dataset": getattr(r, "dataset", a.dataset), "host_stratum": getattr(r, "host_stratum", ""),
                      "host_tile": getattr(r, "host_tile", "")})
        if (i + 1) % 2000 == 0:
            print(f"  {i + 1}/{len(T)}", flush=True)

    I = pd.DataFrame(index)
    if I.file.duplicated().any():
        sys.exit(f"duplicate output files, e.g. {I.file[I.file.duplicated()].iloc[0]}")
    I.to_csv(out / "mirage_index.csv", index=False)
    info = {"dataset": a.dataset, "root": str(root), "training_rows": str(rows_csv), "limit": a.limit,
            "seed": a.seed, "recipe": "float32(float64(host) + layer at rows/columns 50-250), host NaN/inf kept; host row = cutout",
            "rows": I.kind.value_counts().to_dict(),
            "by_region": {k: g.region.value_counts().sort_index().to_dict() for k, g in I.groupby("kind")},
            **counts, "verification": verification}
    with open(out / "build_info.json", "w") as f:
        json.dump(info, f, indent=1)
    print(json.dumps({k: info[k] for k in ("dataset", "rows", "composed", "linked_ready_made", "linked_host")}))
    print(f"Wrote {out / 'mirage_index.csv'}; train with --train_data mirage --mirage_dir {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
