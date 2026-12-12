#!/usr/bin/env python3
"""
Deviation-from-atlas myelin mapping (relative myelin index).

Takes a T1w/T2w ratio map, anchors it to the subject's own high-myelin WM
(95th percentile within deep WM), then compares against a reference myelin
atlas to produce a voxel-wise deviation map.

Areas where subject ratio < atlas expectation (after normalization) suggest
relative hypomyelination or myelin loss.

Usage
-----
    python myelin_deviation.py \
        --ratio ratio_pair.nii.gz \
        --wm wm_pair.nii.gz \
        --brain brainmask.nii.gz \
        [--atlas atlas_ratio.nii.gz] [--atlas-wm atlas_wm.nii.gz] \
        [--atlas-label atlas_labels.nii.gz] \
        [--anchor-pct 95] [--anchor-roi cc_label_id] \
        [--out OUTDIR] [--name pair]

Outputs
-------
ratio_norm_<name>.nii.gz     Subject ratio normalized by anchor (WM anchor ≈ 1)
deviation_<name>.nii.gz      Voxel-wise deviation (subject − atlas), WM only
roi_deviation_<name>.txt     Per-tract deviation summary
qc_deviation_<name>.png      Ratio norm + deviation QC montage

Notes
-----
This produces a RELATIVE myelin index, not absolute myelin %. Without a
T1/T2 ratio atlas scanned on the same protocol, the "atlas" step falls back
to comparing each voxel against the subject's own deep-WM mean.
"""
import argparse
import json
import os
import sys

import nibabel as nib
import numpy as np
import SimpleITK as sitk
from PIL import Image, ImageDraw
from scipy import ndimage

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from t1t2_ratio import load_sitk, sitk_to_np, write_sitk, resample, norm_pct, hot_lut


def deep_wm_mask(wm, brain, erode_mm=3.0, spacing_zyx=None):
    """Erode WM mask to create deep WM (avoid partial volume at edges)."""
    if spacing_zyx is None:
        spacing_zyx = (1.0, 1.0, 1.0)
    d = ndimage.distance_transform_edt(wm, sampling=spacing_zyx)
    deep = d > erode_mm
    deep = deep & brain
    lab, n = ndimage.label(deep)
    if n > 0:
        sizes = ndimage.sum(deep, lab, range(1, n + 1))
        deep = lab == (np.argmax(sizes) + 1)
    return deep


def compute_anchor(ratio, wm, brain, anchor_pct=95, spacing_zyx=None):
    """Robust anchor: anchor_pct-th percentile of ratio within deep WM."""
    deep = deep_wm_mask(wm, brain, erode_mm=3.0, spacing_zyx=spacing_zyx)
    if deep.sum() < 100:
        deep = wm & brain
    vals = ratio[deep]
    vals = vals[np.isfinite(vals)]
    if vals.size == 0:
        return 1.0, deep
    anchor = float(np.percentile(vals, anchor_pct))
    return anchor, deep


def normalize_ratio(ratio, anchor, wm, brain):
    """Normalize ratio so anchor ≈ 1.0."""
    ratio_norm = ratio / max(anchor, 1e-6)
    ratio_norm[~brain] = 0
    return ratio_norm


def load_atlas(atlas_path, atlas_wm_path=None, atlas_label_path=None,
               ref_im=None, label_ids=None):
    """
    Load atlas ratio map and WM mask, resampled to ref_im grid.

    Returns (atlas_ratio_on_ref, atlas_wm_on_ref, atlas_label_on_ref)
    Any may be None if not provided.
    """
    atlas_ratio = None
    atlas_wm = None
    atlas_label = None

    if atlas_path and os.path.isfile(atlas_path):
        atlas_im = load_sitk(atlas_path)
        if ref_im is not None:
            atlas_im = resample(atlas_im, ref_im, sitk.Transform(),
                                interpolator=sitk.sitkLinear)
        atlas_ratio = sitk_to_np(atlas_im)

    if atlas_wm_path and os.path.isfile(atlas_wm_path):
        wm_im = load_sitk(atlas_wm_path)
        if ref_im is not None:
            wm_im = resample(wm_im, ref_im, sitk.Transform(),
                             interpolator=sitk.sitkNearestNeighbor,
                             default=0, pixeltype=sitk.sitkFloat32)
        atlas_wm = sitk_to_np(wm_im) > 0.5

    if atlas_label_path and os.path.isfile(atlas_label_path):
        label_im = load_sitk(atlas_label_path)
        if ref_im is not None:
            label_im = resample(label_im, ref_im, sitk.Transform(),
                                interpolator=sitk.sitkNearestNeighbor,
                                default=0, pixeltype=sitk.sitkFloat32)
        atlas_label = sitk_to_np(label_im)

    return atlas_ratio, atlas_wm, atlas_label


def smooth_deviation(deviation, wm, brain, spacing_zyx, fwhm_mm=4.0):
    """Smooth deviation map with Gaussian (FWHM in mm) within WM only."""
    if fwhm_mm <= 0:
        return deviation
    sigma = [max(fwhm_mm / 2.355 / s, 1e-3) for s in spacing_zyx]
    dev_finite = np.nan_to_num(deviation, nan=0.0)
    sm = ndimage.gaussian_filter(dev_finite, sigma=sigma, mode="nearest")
    # Renormalize: only smooth within WM, keep NaN outside
    sm[~brain] = np.nan
    return sm


def compute_deviation(ratio_norm, wm, brain, atlas_ratio, atlas_wm,
                      atlas_label, label_ids, spacing_zyx, vox_ml,
                      smooth_fwhm=4.0):
    """
    Compute voxel-wise deviation: subject − atlas.

    If atlas_ratio is None, fall back to subject's own deep-WM mean as
    the "expected" value (subject-internal deviation).
    """
    deviation = np.zeros_like(ratio_norm)
    deviation[~brain] = np.nan

    if atlas_ratio is not None:
        # Voxel-wise: subject − atlas (both normalized to their own anchors)
        valid = wm & brain & ~np.isnan(atlas_ratio)
        deviation[valid] = ratio_norm[valid] - atlas_ratio[valid]
        deviation[~valid & brain] = np.nan
    else:
        # Subject-internal: each WM voxel vs subject's own deep-WM mean
        deep = deep_wm_mask(wm, brain, erode_mm=3.0, spacing_zyx=spacing_zyx)
        if deep.sum() < 100:
            deep = wm & brain
        subject_mean = float(np.median(ratio_norm[deep]))
        deviation[wm & brain] = ratio_norm[wm & brain] - subject_mean

    # Spatial smoothing within WM
    deviation = smooth_deviation(deviation, wm, brain, spacing_zyx,
                                 fwhm_mm=smooth_fwhm)

    # Per-tract summary if labels provided
    tract_summary = []
    if atlas_label is not None and label_ids is not None:
        for label_id in label_ids:
            tract_mask = (atlas_label == label_id) & wm & brain
            if tract_mask.sum() < 50:
                continue
            subj_vals = ratio_norm[tract_mask]
            dev_vals = deviation[tract_mask]
            dev_vals = dev_vals[np.isfinite(dev_vals)]
            tract_summary.append({
                "label_id": int(label_id),
                "voxels": int(tract_mask.sum()),
                "volume_ml": round(float(tract_mask.sum() * vox_ml), 2),
                "subject_mean_ratio": round(float(np.median(subj_vals)), 4),
                "mean_deviation": round(float(np.median(dev_vals)), 4) if dev_vals.size else None,
                "std_deviation": round(float(np.std(dev_vals)), 4) if dev_vals.size else None,
                "pct_below_atlas": round(float((dev_vals < 0).mean() * 100), 1) if dev_vals.size else None,
            })

    return deviation, tract_summary


def make_qc(fname, ratio_norm, deviation, wm, brain, stats, title):
    zz = int(np.argmax(brain.sum(axis=(0, 1))))
    yy = int(np.argmax(brain.sum(axis=(0, 2))))
    xx = int(np.argmax(brain.sum(axis=(1, 2))))
    views = [
        ("axial", lambda a: np.flipud(a[:, :, zz].T)),
        ("coronal", lambda a: np.flipud(a[:, yy, :].T)),
        ("sagittal", lambda a: np.flipud(a[xx, :, :].T)),
    ]
    tile, pad = 320, 24
    canvas = Image.new("RGB", (3 * tile + 32, 2 * (tile + pad) + 90), "black")
    dr = ImageDraw.Draw(canvas)
    dr.text((10, 8), title, fill="white")

    # Diverging colormap limits for deviation (symmetric around 0)
    dev_vals = deviation[wm & brain]
    dev_vals = dev_vals[np.isfinite(dev_vals)]
    if dev_vals.size > 0:
        dev_abs = max(abs(np.percentile(dev_vals, 2)),
                      abs(np.percentile(dev_vals, 98)))
    else:
        dev_abs = 1.0

    rows = [("Ratio norm (WM≈1)", ratio_norm, False),
            (f"Deviation (±{dev_abs:.2f})", deviation, True)]
    for r, (lab, arr, is_dev) in enumerate(rows):
        for c, (vname, fn) in enumerate(views):
            if is_dev:
                # Diverging colormap: blue=negative, white=zero, red=positive
                sl = fn(arr)  # e.g., deviation[:, :, zz].T
                sl = np.flipud(sl)
                rgb = np.zeros((sl.shape[0], sl.shape[1], 3), dtype=np.uint8)
                valid = np.isfinite(sl)
                # Clip to symmetric range
                clipped = np.clip(sl, -dev_abs, dev_abs)
                # Normalize to [0,1] where 0.5 = zero; NaN stays NaN
                with np.errstate(invalid='ignore'):
                    norm = (clipped + dev_abs) / (2 * dev_abs)
                norm = np.clip(norm, 0, 1)
                norm = np.where(np.isfinite(norm), norm, 0.5)  # NaN → white
                # Blue (0,0,255) at norm=0, white (255,255,255) at norm=0.5,
                # red (255,0,0) at norm=1
                r_ch = np.clip((norm - 0.5) * 2 * 255, 0, 255).astype(np.uint8)
                g_ch = (255 - np.abs((norm - 0.5) * 2 * 255)).astype(np.uint8)
                b_ch = np.clip((0.5 - norm) * 2 * 255, 0, 255).astype(np.uint8)
                rgb[..., 0] = r_ch
                rgb[..., 1] = g_ch
                rgb[..., 2] = b_ch
                # NaN/outside brain = black
                rgb[~valid] = [0, 0, 0]
                im = Image.fromarray(rgb).resize((tile, tile), Image.BILINEAR)
            else:
                v = norm_pct(fn(arr), (1, 99))
                v8 = (v * 255).astype(np.uint8)
                im = Image.fromarray(np.dstack([v8, v8, v8])).resize((tile, tile),
                                                                     Image.BILINEAR)
            x, y = 8 + c * (tile + 8), 40 + r * (tile + pad)
            canvas.paste(im, (x, y))
            dr.text((x + 5, y + 3), f"{lab} {vname}", fill="yellow")
    y = 40 + 2 * (tile + pad) + 6
    lines = [
        f"anchor (p{stats['anchor_pct']}) = {stats['anchor']:.3f}",
        f"brain {stats['brain_ml']:.0f} mL | WM {stats['wm_ml']:.0f} | "
        f"deep WM {stats['deep_wm_ml']:.0f} mL",
        f"mean deviation: {stats['mean_dev']:.3f} | "
        f"pct WM below atlas: {stats['pct_below']:.1f}%",
        f"atlas: {'yes' if stats['has_atlas'] else 'no (subject-internal)'}",
    ]
    for i, line in enumerate(lines):
        dr.text((10, y + 14 * i), line, fill="white")
    canvas.save(fname)
    print(f"wrote {fname}")


def median_of(a, m):
    v = a[m]
    v = v[np.isfinite(v)]
    return float(np.median(v)) if v.size else float("nan")


def main():
    ap = argparse.ArgumentParser(description="Deviation-from-atlas myelin mapping")
    ap.add_argument("--ratio", required=True, help="T1/T2 ratio NIfTI")
    ap.add_argument("--wm", required=True, help="WM mask NIfTI")
    ap.add_argument("--brain", required=True, help="brain mask NIfTI")
    ap.add_argument("--atlas", default=None,
                    help="Atlas T1/T2 ratio map NIfTI (optional)")
    ap.add_argument("--atlas-wm", default=None,
                    help="Atlas WM mask NIfTI (optional)")
    ap.add_argument("--atlas-label", default=None,
                    help="Atlas anatomical label map NIfTI (optional, JHU-ICBM)")
    ap.add_argument("--label-ids", default=None,
                    help="Comma-separated label IDs for per-tract summary")
    ap.add_argument("--anchor-pct", type=float, default=95.0,
                    help="Percentile for anchor within deep WM (default 95)")
    ap.add_argument("--anchor-erode-mm", type=float, default=3.0,
                    help="Erosion mm for deep WM mask (default 3)")
    ap.add_argument("--smooth-fwhm", type=float, default=4.0,
                    help="Gaussian smoothing FWHM in mm for deviation map (default 4, 0=off)")
    ap.add_argument("--out", default="./deviation_out", help="output directory")
    ap.add_argument("--name", default="pair", help="output name prefix")
    args = ap.parse_args()

    out = args.out
    os.makedirs(out, exist_ok=True)

    ratio_im = load_sitk(args.ratio)
    wm_im = load_sitk(args.wm)
    brain_im = load_sitk(args.brain)

    ratio_a = sitk_to_np(ratio_im)
    wm_a = sitk_to_np(wm_im) > 0.5
    brain_a = sitk_to_np(brain_im) > 0.5
    spacing = ratio_im.GetSpacing()
    spacing_zyx = (spacing[2], spacing[1], spacing[0])
    vox_ml = float(np.prod(spacing)) / 1000.0

    # ---- anchor + normalization
    anchor, deep_wm = compute_anchor(ratio_a, wm_a, brain_a,
                                     anchor_pct=args.anchor_pct,
                                     spacing_zyx=spacing_zyx)
    ratio_norm = normalize_ratio(ratio_a, anchor, wm_a, brain_a)

    # ---- load atlas (optional)
    atlas_ratio, atlas_wm, atlas_label = load_atlas(
        args.atlas, args.atlas_wm, args.atlas_label, ref_im=ratio_im)

    label_ids = None
    if args.label_ids:
        label_ids = [int(x.strip()) for x in args.label_ids.split(",")]

    # ---- deviation
    deviation, tract_summary = compute_deviation(
        ratio_norm, wm_a, brain_a, atlas_ratio, atlas_wm,
        atlas_label, label_ids, spacing_zyx, vox_ml,
        smooth_fwhm=args.smooth_fwhm)

    # ---- stats
    dev_vals = deviation[wm_a & brain_a]
    dev_vals = dev_vals[np.isfinite(dev_vals)]
    stats = {
        "ratio": args.ratio,
        "wm": args.wm,
        "brain": args.brain,
        "atlas": args.atlas,
        "anchor_pct": args.anchor_pct,
        "anchor": round(anchor, 4),
        "deep_wm_ml": round(float(deep_wm.sum() * vox_ml), 1),
        "brain_ml": round(float(brain_a.sum() * vox_ml), 1),
        "wm_ml": round(float(wm_a.sum() * vox_ml), 1),
        "has_atlas": atlas_ratio is not None,
        "mean_dev": round(float(np.median(dev_vals)), 4) if dev_vals.size else None,
        "std_dev": round(float(np.std(dev_vals)), 4) if dev_vals.size else None,
        "pct_below": round(float((dev_vals < 0).mean() * 100), 1) if dev_vals.size else None,
        "tract_summary": tract_summary,
    }
    print(f"anchor p{args.anchor_pct} = {anchor:.3f}")
    print(f"deep WM = {stats['deep_wm_ml']:.0f} mL")
    print(f"mean deviation = {stats['mean_dev']:.3f}")
    print(f"pct WM below atlas = {stats['pct_below']:.1f}%")

    # ---- save outputs
    def save(name, arr):
        write_sitk(arr, ratio_im, os.path.join(out, name))

    save(f"ratio_norm_{args.name}.nii.gz", ratio_norm)
    save(f"deviation_{args.name}.nii.gz", deviation)
    save(f"deepwm_{args.name}.nii.gz", deep_wm.astype(np.float32))

    with open(os.path.join(out, "report.json"), "w") as f:
        json.dump(stats, f, indent=2)

    if tract_summary:
        with open(os.path.join(out, f"roi_deviation_{args.name}.txt"), "w") as f:
            f.write("Per-tract deviation summary\n")
            f.write("=" * 60 + "\n")
            for t in tract_summary:
                f.write(f"\nLabel {t['label_id']}: {t['volume_ml']:.1f} mL\n")
                f.write(f"  subject mean ratio: {t['subject_mean_ratio']:.3f}\n")
                f.write(f"  mean deviation: {t['mean_deviation']:.3f}\n")
                f.write(f"  std deviation: {t['std_deviation']:.3f}\n")
                f.write(f"  % voxels below atlas: {t['pct_below_atlas']:.1f}%\n")

    make_qc(os.path.join(out, f"qc_deviation_{args.name}.png"),
            ratio_norm, deviation, wm_a, brain_a, stats,
            f"{args.name}: myelin deviation (anchor p{args.anchor_pct} = {anchor:.2f})")
    print(f"done: {out}")


if __name__ == "__main__":
    main()
