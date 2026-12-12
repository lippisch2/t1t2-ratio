#!/usr/bin/env bash
#
# t1t2_ratio.sh — compute a T1w/T2w ratio (Glasser-style relative myelin proxy)
#
# Usage:
#   ./t1t2_ratio.sh --t1 T1.nii.gz --t2 T2.nii.gz \
#                   [--flair FLAIR.nii.gz] [--grid REF.nii.gz] \
#                   [--out OUTDIR] [--name pair]
#
# Outputs (in OUTDIR):
#   ratio_<name>.nii.gz   T1/T2 ratio, WM median = 1 (primary output)
#   ratio_<name>_raw.nii.gz uncorrected ratio
#   t1_<name>_on_grid.nii.gz / t2_<name>_on_grid.nii.gz  inputs on common grid
#   brainmask.nii.gz, wm/gm/csf_<name>.nii.gz  masks
#   qc_<name>.png         visual QC montage
#   report.json           numeric stats
#
# Notes:
#   * This is a RELATIVE myelin proxy, not quantitative MWF/MWC.
#   * True myelin water fraction requires multi-echo T2 decay data.
#
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PY="${SCRIPT_DIR}/t1t2_ratio.py"

usage() {
    sed -n '2,18p' "$0"
    exit 0
}

# ------------------------------------------------------------------ parse args
T1=""; T2=""; FLAIR=""; GRID=""; MASKGRID=""; NO_DEEPBET="false"; OUT="./t1t2_out"; NAME="pair"
while [[ $# -gt 0 ]]; do
    case "$1" in
        --t1)      T1="$2"; shift 2 ;;
        --t2)      T2="$2"; shift 2 ;;
        --flair)   FLAIR="$2"; shift 2 ;;
        --grid)    GRID="$2"; shift 2 ;;
        --maskgrid) MASKGRID="$2"; shift 2 ;;
        --no-deepbet) NO_DEEPBET="true"; shift 1 ;;
        --out)     OUT="$2"; shift 2 ;;
        --name)    NAME="$2"; shift 2 ;;
        -h|--help) usage ;;
        *) echo "unknown option: $1" >&2; usage ;;
    esac
done

# ------------------------------------------------------------------ validation
[[ -z "$T1" || -z "$T2" ]] && { echo "error: --t1 and --t2 are required" >&2; usage; }
[[ -f "$T1" ]] || { echo "error: T1 not found: $T1" >&2; exit 1; }
[[ -f "$T2" ]] || { echo "error: T2 not found: $T2" >&2; exit 1; }
[[ -n "$FLAIR" && ! -f "$FLAIR" ]] && { echo "error: FLAIR not found: $FLAIR" >&2; exit 1; }
[[ -n "$GRID" && ! -f "$GRID" ]] && { echo "error: grid not found: $GRID" >&2; exit 1; }
[[ -n "$MASKGRID" && ! -f "$MASKGRID" ]] && { echo "error: maskgrid not found: $MASKGRID" >&2; exit 1; }

# ------------------------------------------------------------------ dependencies
command -v python3 >/dev/null 2>&1 || { echo "error: python3 not found" >&2; exit 1; }
python3 -c "import nibabel, SimpleITK, numpy, scipy, PIL" >/dev/null 2>&1 || {
    echo "error: missing Python dependencies (run: pip install nibabel SimpleITK numpy scipy pillow)" >&2
    exit 1
}

mkdir -p "$OUT"

# ------------------------------------------------------------------ run
CMD=(python3 "$PY" --t1 "$T1" --t2 "$T2" --out "$OUT" --name "$NAME")
[[ -n "$FLAIR" ]] && CMD+=(--flair "$FLAIR")
[[ -n "$GRID" ]]  && CMD+=(--grid "$GRID")
[[ -n "$MASKGRID" ]] && CMD+=(--maskgrid "$MASKGRID")
[[ "$NO_DEEPBET" == "true" ]] && CMD+=(--no-deepbet)

echo "[t1t2_ratio] T1=$T1"
echo "[t1t2_ratio] T2=$T2"
[[ -n "$FLAIR" ]] && echo "[t1t2_ratio] FLAIR=$FLAIR"
[[ -n "$GRID" ]]  && echo "[t1t2_ratio] GRID=$GRID"
[[ -n "$MASKGRID" ]] && echo "[t1t2_ratio] MASKGRID=$MASKGRID"
[[ "$NO_DEEPBET" == "true" ]] && echo "[t1t2_ratio] NO_DEEPBET=true"
echo "[t1t2_ratio] OUT=$OUT  NAME=$NAME"
echo "----------------------------------------------------------------------"
"${CMD[@]}"

echo "----------------------------------------------------------------------"
echo "[t1t2_ratio] outputs in $OUT/"
ls -1 "$OUT"
