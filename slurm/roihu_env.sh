# shellcheck shell=bash
# Source this on CSC Roihu (login node or inside a job) before running anything from this repository:
#
#   source slurm/roihu_env.sh
#
# It loads the PyTorch module, activates the project venv on top of it (made by slurm/setup_roihu.sh, which adds the
# packages the module lacks, e.g. timm), and points the pipelines at the Roihu copies of the data through the
# LENSDET_* variables that datasets/sources.py reads, so no path arguments are needed (they still override).
#
# Every setting can be overridden from the environment before sourcing, e.g.
#   LENSDET_MODULE=python-pytorch/2.10 source slurm/roihu_env.sh
# Not `set -u` safe on purpose: the module system is not.

LENSDET_PROJECT_DIR="${LENSDET_PROJECT_DIR:-/scratch/ituomine/COSMOS-WEB-LENS}"
# Pinned, so that every final run uses the same PyTorch even if CSC moves its default (on 2026-12-06 Roihu had 2.10 and
# 2.13, default 2.13). The venv is built on top of this module: after changing it, make a new venv (LENSDET_VENV).
LENSDET_MODULE="${LENSDET_MODULE:-python-pytorch/2.13}"
LENSDET_VENV="${LENSDET_VENV:-$LENSDET_PROJECT_DIR/venv-lensdet}"

module load "$LENSDET_MODULE" || { echo "roihu_env.sh: 'module load $LENSDET_MODULE' failed" >&2; return 1 2>/dev/null || exit 1; }
if [ -f "$LENSDET_VENV/bin/activate" ]; then
  # shellcheck disable=SC1091
  source "$LENSDET_VENV/bin/activate"
else
  echo "roihu_env.sh: no venv at $LENSDET_VENV yet (run slurm/setup_roihu.sh once on a login node)" >&2
fi

export LENSDET_PRISM_DIR="${LENSDET_PRISM_DIR:-$LENSDET_PROJECT_DIR/prism_jwst_cosmosweb_v5}"
# The PRISM data the runs use: lenses and non-lenses in two folders of .npz files. These take precedence over
# LENSDET_PRISM_DIR; set both to "" before sourcing to fall back to it.
export LENSDET_PRISM_LENS_DIR="${LENSDET_PRISM_LENS_DIR-$LENSDET_PROJECT_DIR/prism_jwst_cosmosweb_v5/unified_npz}"
export LENSDET_PRISM_NONLENS_DIR="${LENSDET_PRISM_NONLENS_DIR-$LENSDET_PROJECT_DIR/prism_jwst_nonlens_8k_400px/unified_npz}"
# Metadata key of the lens .npz files whose value groups lenses for the split: lenses sharing it always land in the same
# split. The unified_npz lenses have no base_lens_id; each is built on a TNG lens galaxy (tng_lens.halo_id), so lenses
# that reuse one lens galaxy stay together and no test lens shows a galaxy the model was trained on.
# slurm/setup_roihu.sh prints how many groups this gives.
export LENSDET_PRISM_GROUP_KEY="${LENSDET_PRISM_GROUP_KEY:-tng_lens.halo_id}"
# MIRAGE images in the pipelines' layout, made once by scripts/build_mirage_images.py --out "$LENSDET_MIRAGE_DIR"
# (outside mock-lens-modeling, whose datasets are frozen; ready-made v1.1 images are symlinked, not copied)
export LENSDET_MIRAGE_DIR="${LENSDET_MIRAGE_DIR:-$LENSDET_PROJECT_DIR/lensdet_mirage/mirage_v1_1}"
export LENSDET_MIRAGE_ROOT="${LENSDET_MIRAGE_ROOT:-$LENSDET_PROJECT_DIR/mock-lens-modeling}"  # where MIRAGE is built from
export LENSDET_COSMOS_ROOT="${LENSDET_COSMOS_ROOT:-$LENSDET_PROJECT_DIR/mock-lens-modeling}"  # all four real sources
export PYTHON="${PYTHON:-python3}"          # the interpreter scripts/run_seeds.sh uses
export HF_HUB_OFFLINE=1                     # compute nodes have no internet; weights come from weights/
export MPLBACKEND=Agg
export MPLCONFIGDIR="${MPLCONFIGDIR:-${TMPDIR:-/tmp}/mpl-$USER}"
if [ -n "${SLURM_CPUS_PER_TASK:-}" ]; then export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK"; fi
