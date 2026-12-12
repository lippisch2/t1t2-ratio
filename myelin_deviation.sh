#!/usr/bin/env bash
#
# myelin_deviation.sh — deviation-from-atlas myelin mapping
#
# Computes a relative myelin deviation map from a T1w/T2w ratio map:
#   1. Anchors ratio to subject's own high-myelin WM (configurable percentile
#      within deep WM eroded mask) → ratio_norm (WM anchor ≈ 1)
#   2. Computes voxel-wise deviation: ratio_norm − atlas_ratio
#      (or subject-internal deep-WM mean if no atlas provided)
#   3. Spatially smooths deviation within WM
#   4. Produces per-tract summary if an anatomical atlas (e.g. JHU-ICBM)
#      and label IDs are provided
#
# Usage:
#   ./myelin_deviation.sh --ratio ratio_pair.nii.gz \
#                         --wm wm_pair.nii.gz --brain brainmask.nii.gz \
#                         [--atlas atlas_ratio.nii.gz] \
#                         [--atlas-wm atlas_wm.nii.gz] \
#                         [--atlas-label atlas_labels.nii.gz] \
#                         [--label-ids "2,3,4"] [--anchor-pct 95] \
#                         [--smooth-fwhm 4] [--out OUTDIR] [--name pair]
#
# Outputs (in OUTDIR):
#   ratio_norm_<name>.nii.gz     ratio normalized by anchor (WM anchor ≈ 1)
#   deviation_<name>.nii.gz      voxel-wise deviation (blue=below atlas)
#   deepwm_<name>.nii.gz         deep WM mask used for anchoring
#   qc_deviation_<name>.png      ratio norm + deviation QC montage
#   report.json                  numeric stats
#   roi_deviation_<name>.txt     per-tract deviation summary (if labels given)
#
# Notes:
#   This produces a RELATIVE myelin index, not absolute myelin %.
#   Without a T1/T2 ratio atlas scanned on the same protocol, deviation is
#   computed against the subject's own deep-WM mean (subject-internal).
#
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PY="${SCRIPT_DIR}/myelin_deviation.py"

usage() {
    sed -n '2,26p' "$0"
    exit 0
}

RATIO=""; WM=""; BRAIN=""; ATLAS=""; ATLAS_WM=""; ATLAS_LABEL=""; LABEL_IDS=""
ANCHOR_PCT="95"; ANCHOR_ERODE_MM="3"; SMOOTH_FWHM="4"
OUT="./deviation_out"; NAME="pair"

while [[ $# -gt 0 ]]; do
    case "$1" in
        --ratio)            RATIO="$2"; shift 2 ;;
        --wm)               WM="$2"; shift 2 ;;
        --brain)            BRAIN="$2"; shift 2 ;;
        --atlas)            ATLAS="$2"; shift 2 ;;
        --atlas-wm)         ATLAS_WM="$2"; shift 2 ;;
        --atlas-label)      ATLAS_LABEL="$2"; shift 2 ;;
        --label-ids)        LABEL_IDS="$2"; shift 2 ;;
        --anchor-pct)       ANCHOR_PCT="$2"; shift 2 ;;
        --anchor-erode-mm)  ANCHOR_ERODE_MM="$2"; shift 2 ;;
        --smooth-fwhm)      SMOOTH_FWHM="$2"; shift 2 ;;
        --out)              OUT="$2"; shift 2 ;;
        --name)             NAME="$2"; shift 2 ;;
        -h|--help) usage ;;
        *) echo "unknown option: $1" >&2; usage ;;
    esac
done

[[ -z "$RATIO" || -z "$WM" || -z "$BRAIN" ]] && {
    echo "error: --ratio, --wm, and --brain are required" >&2; usage; }
[[ -f "$RATIO" ]] || { echo "error: ratio not found: $RATIO" >&2; exit 1; }
[[ -f "$WM" ]] || { echo "error: WM mask not found: $WM" >&2; exit 1; }
[[ -f "$BRAIN" ]] || { echo "error: brain mask not found: $BRAIN" >&2; exit 1; }
[[ -n "$ATLAS" && ! -f "$ATLAS" ]] && { echo "error: atlas not found: $ATLAS" >&2; exit 1; }
[[ -n "$ATLAS_WM" && ! -f "$ATLAS_WM" ]] && { echo "error: atlas WM not found: $ATLAS_WM" >&2; exit 1; }
[[ -n "$ATLAS_LABEL" && ! -f "$ATLAS_LABEL" ]] && { echo "error: atlas label not found: $ATLAS_LABEL" >&2; exit 1; }

command -v python3 >/dev/null 2>&1 || { echo "error: python3 not found" >&2; exit 1; }
python3 -c "import nibabel, SimpleITK, numpy, scipy, PIL" >/dev/null 2>&1 || {
    echo "error: missing Python deps (pip install nibabel SimpleITK numpy scipy pillow)" >&2; exit 1; }

mkdir -p "$OUT"

CMD=(python3 "$PY" --ratio "$RATIO" --wm "$WM" --brain "$BRAIN" \
     --out "$OUT" --name "$NAME")
[[ -n "$ATLAS" ]]      && CMD+=(--atlas "$ATLAS")
[[ -n "$ATLAS_WM" ]]   && CMD+=(--atlas-wm "$ATLAS_WM")
[[ -n "$ATLAS_LABEL" ]] && CMD+=(--atlas-label "$ATLAS_LABEL")
[[ -n "$LABEL_IDS" ]]  && CMD+=(--label-ids "$LABEL_IDS")
CMD+=(--anchor-pct "$ANCHOR_PCT")
CMD+=(--anchor-erode-mm "$ANCHOR_ERODE_MM")
CMD+=(--smooth-fwhm "$SMOOTH_FWHM")

echo "[myelin_deviation] ratio=$RATIO"
echo "[myelin_deviation] wm=$WM"
echo "[myelin_deviation] brain=$BRAIN"
[[ -n "$ATLAS" ]]      && echo "[myelin_deviation] atlas=$ATLAS"
[[ -n "$ATLAS_WM" ]]   && echo "[myelin_deviation] atlas_wm=$ATLAS_WM"
[[ -n "$ATLAS_LABEL" ]] && echo "[myelin_deviation] atlas_label=$ATLAS_LABEL"
[[ -n "$LABEL_IDS" ]]  && echo "[myelin_deviation] label_ids=$LABEL_IDS"
echo "[myelin_deviation] anchor_pct=$ANCHOR_PCT anchor_erode_mm=$ANCHOR_ERODE_MM smooth_fwhm=$SMOOTH_FWHM"
echo "[myelin_deviation] OUT=$OUT NAME=$NAME"
echo "----------------------------------------------------------------------"
"${CMD[@]}"

echo "----------------------------------------------------------------------"
echo "[myelin_deviation] outputs in $OUT/"
ls -1 "$OUT"
