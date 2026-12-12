#!/usr/bin/env bash
#
# myelin_deviation.sh — deviation-from-atlas myelin mapping with MNI registration
#
# Computes a relative myelin deviation map from a T1w/T2w ratio map:
#   1. Anchors subject ratio to subject's own high-myelin WM (percentile within
#      deep WM eroded mask) → ratio_norm (WM anchor ≈ 1)
#   2. Anchors reference ratio similarly
#   3. Rigidly registers subject ratio, WM, brain, AND reference ratio to MNI152
#   4. Re-anchors both in MNI space
#   5. Computes voxel-wise deviation: subject_norm − reference_norm in MNI space
#   6. Spatially smooths deviation within WM
#   7. Resamples deviation back to original subject grid
#
# Usage:
#   ./myelin_deviation.sh --ratio ratio_pair.nii.gz \
#                         --wm wm_pair.nii.gz --brain brainmask.nii.gz \
#                         --reference-ratio ref_ratio.nii.gz \
#                         --mni MNI152_T1_2mm.nii.gz \
#                         [--anchor-pct 95] [--anchor-erode-mm 3] \
#                         [--smooth-fwhm 4] [--out OUTDIR] [--name pair]
#
# Outputs (in OUTDIR):
#   ratio_norm_<name>.nii.gz         ratio normalized by anchor (WM anchor ≈ 1)
#   ratio_norm_mni_<name>.nii.gz     subject ratio norm in MNI space
#   deviationmapmni_<name>.nii.gz    deviation map in MNI space
#   deviationmaporig_<name>.nii.gz   deviation map resampled to original grid
#   deepwm_<name>.nii.gz             deep WM mask used for anchoring
#   qc_deviation_<name>.png          ratio norm + deviation QC montage
#   report.json                      numeric stats
#
# Notes:
#   This produces a RELATIVE myelin index, not absolute myelin %.
#   Deviation = subject_ratio_norm − reference_ratio_norm.
#   Negative values (blue) = subject has lower myelin than reference.
#
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PY="${SCRIPT_DIR}/myelin_deviation.py"

usage() {
    sed -n '2,26p' "$0"
    exit 0
}

RATIO=""; WM=""; BRAIN=""; REFERENCE_RATIO=""; MNI=""
ANCHOR_PCT="95"; ANCHOR_ERODE_MM="3"; SMOOTH_FWHM="4"
OUT="./deviation_out"; NAME="pair"

while [[ $# -gt 0 ]]; do
    case "$1" in
        --ratio)            RATIO="$2"; shift 2 ;;
        --wm)               WM="$2"; shift 2 ;;
        --brain)            BRAIN="$2"; shift 2 ;;
        --reference-ratio)  REFERENCE_RATIO="$2"; shift 2 ;;
        --mni)              MNI="$2"; shift 2 ;;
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
[[ -z "$REFERENCE_RATIO" ]] && {
    echo "error: --reference-ratio is required" >&2; usage; }
[[ -z "$MNI" ]] && {
    echo "error: --mni is required" >&2; usage; }
[[ -f "$RATIO" ]] || { echo "error: ratio not found: $RATIO" >&2; exit 1; }
[[ -f "$WM" ]] || { echo "error: WM mask not found: $WM" >&2; exit 1; }
[[ -f "$BRAIN" ]] || { echo "error: brain mask not found: $BRAIN" >&2; exit 1; }
[[ -f "$REFERENCE_RATIO" ]] || { echo "error: reference ratio not found: $REFERENCE_RATIO" >&2; exit 1; }
[[ -f "$MNI" ]] || { echo "error: MNI template not found: $MNI" >&2; exit 1; }

command -v python3 >/dev/null 2>&1 || { echo "error: python3 not found" >&2; exit 1; }
python3 -c "import nibabel, SimpleITK, numpy, scipy, PIL" >/dev/null 2>&1 || {
    echo "error: missing Python deps (pip install nibabel SimpleITK numpy scipy pillow)" >&2; exit 1; }

mkdir -p "$OUT"

CMD=(python3 "$PY" --ratio "$RATIO" --wm "$WM" --brain "$BRAIN" \
     --reference-ratio "$REFERENCE_RATIO" --mni "$MNI" \
     --out "$OUT" --name "$NAME")
CMD+=(--anchor-pct "$ANCHOR_PCT")
CMD+=(--anchor-erode-mm "$ANCHOR_ERODE_MM")
CMD+=(--smooth-fwhm "$SMOOTH_FWHM")

echo "[myelin_deviation] ratio=$RATIO"
echo "[myelin_deviation] wm=$WM"
echo "[myelin_deviation] brain=$BRAIN"
echo "[myelin_deviation] reference_ratio=$REFERENCE_RATIO"
echo "[myelin_deviation] mni=$MNI"
echo "[myelin_deviation] anchor_pct=$ANCHOR_PCT anchor_erode_mm=$ANCHOR_ERODE_MM smooth_fwhm=$SMOOTH_FWHM"
echo "[myelin_deviation] OUT=$OUT NAME=$NAME"
echo "----------------------------------------------------------------------"
"${CMD[@]}"

echo "----------------------------------------------------------------------"
echo "[myelin_deviation] outputs in $OUT/"
ls -1 "$OUT"
