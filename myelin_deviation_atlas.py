#!/usr/bin/env python3
"""
Deviation-from-atlas myelin mapping using a true myelin water atlas.

Takes a subject T1w/T2w ratio map, registers it to the myelin water atlas
(already in MNI152 space), anchors both subject and atlas to their own
high-myelin WM (p95 within deep WM), computes voxel-wise deviation
(subject_norm − atlas_norm) in atlas space, then resamples back to the
subject's original grid.

Usage
-----
    python myelin_deviation_atlas.py \
        --ratio subject_ratio.nii.gz \
        --wm subject_wm.nii.gz \
        --brain subject_brain.nii.gz \
        --atlas /path/to/Atlas_Mean.nii.gz \
        [--anchor-pct 95] [--anchor-erode-mm 3] \
        [--smooth-fwhm 4] [--out OUTDIR] [--name pair]

Outputs
-------
ratio_norm_<name>.nii.gz         Subject ratio normalized by anchor (WM anchor ≈ 1)
deviationmapmni_<name>.nii.gz    Deviation map in MNI/atlas space
deviationmaporig_<name>.nii.gz   Deviation map resampled to original input grid
deepwm_<name>.nii.gz             Deep WM mask used for anchoring
qc_deviation_<name>.png          Ratio norm + deviation QC montage
report.json                      Numeric stats

Notes
-----
This produces a RELATIVE myelin index, not absolute myelin %.
Deviation = subject_ratio_norm − atlas_ratio_norm.
Negative values (blue) = subject has lower myelin than atlas expectation.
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
from t1t2_ratio import load_sitk, sitk_to_np, write_sitk, resample, norm_pct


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
    """Normalize ratio so anchor ≈ 1.0. Handles shape mismatch."""
    if ratio.shape != brain.shape:
        ratio_im = sitk.GetImageFromArray(ratio.astype(np.float32))
        brain_im = sitk.GetImageFromArray(brain.astype(np.uint8))
        brain_res = sitk.Resample(brain_im, ratio_im, sitk.Transform(),
                                  interpolator=sitk.sitkNearestNeighbor,
                                  default=0, pixeltype=sitk.sitkUInt8)
        brain = sitk.GetArrayFromImage(brain_res) > 0.5
    ratio_norm = ratio / max(anchor, 1e-6)
    ratio_norm[~brain] = 0
    return ratio_norm


def rigid_register(moving, fixed):
    """Rigid MI registration: returns transform mapping moving -> fixed."""
    init = sitk.CenteredTransformInitializer(
        fixed, moving, sitk.Euler3DTransform(),
        sitk.CenteredTransformInitializerFilter.MOMENTS,
    )
    reg = sitk.ImageRegistrationMethod()
    reg.SetMetricAsMattesMutualInformation(numberOfHistogramBins=48)
    reg.SetMetricSamplingStrategy(reg.RANDOM)
    reg.SetMetricSamplingPercentage(0.10, seed=42)
    reg.SetInterpolator(sitk.sitkLinear)
    reg.SetOptimizerAsRegularStepGradientDescent(
        learningRate=1.0, minStep=1e-6, numberOfIterations=400,
        relaxationFactor=0.5, gradientMagnitudeTolerance=1e-9,
    )
    reg.SetOptimizerScalesFromPhysicalShift()
    reg.SetShrinkFactorsPerLevel([4, 2, 1])
    reg.SetSmoothingSigmasPerLevel([2, 1, 0])
    reg.SmoothingSigmasAreSpecifiedInPhysicalUnitsOn()
    reg.SetInitialTransform(init, inPlace=False)
    tx = reg.Execute(fixed, moving)
    return tx


def resample_image(moving, ref, tx=None, interpolator=sitk.sitkLinear,
                   default=0.0, pixeltype=None):
    """Resample moving image onto ref grid with optional transform."""
    if tx is None:
        tx = sitk.Transform()
    if pixeltype is None:
        pixeltype = moving.GetPixelID()
    return sitk.Resample(moving, ref, tx, interpolator, default, pixeltype)


def smooth_deviation(deviation, wm, brain, spacing_zyx, fwhm_mm=4.0):
    """Smooth deviation map with Gaussian (FWHM in mm) within WM only."""
    if fwhm_mm <= 0:
        return deviation
    sigma = [max(fwhm_mm / 2.355 / s, 1e-3) for s in spacing_zyx]
    dev_finite = np.nan_to_num(deviation, nan=0.0)
    sm = ndimage.gaussian_filter(dev_finite, sigma=sigma, mode="nearest")
    sm[~brain] = np.nan
    return sm


def make_qc(fname, ratio_norm, deviation, wm, brain, stats, title,
            deviation_mode="subtract"):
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

    # Diverging colormap: centered at 0 for subtract, at 1.0 for ratio
    dev_vals = deviation[wm & brain]
    dev_vals = dev_vals[np.isfinite(dev_vals)]
    if deviation_mode == "ratio":
        center = 1.0
        if dev_vals.size > 0:
            # Symmetric around 1.0 in log-ish space: use linear distance from 1
            dev_abs = max(abs(np.percentile(dev_vals, 2) - center),
                          abs(np.percentile(dev_vals, 98) - center))
        else:
            dev_abs = 0.5
    else:
        center = 0.0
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
                sl = np.flipud(fn(arr).T)
                rgb = np.zeros((sl.shape[0], sl.shape[1], 3), dtype=np.uint8)
                valid = np.isfinite(sl)
                # Map to [-dev_abs, +dev_abs] relative to center
                shifted = sl - center
                clipped = np.clip(shifted, -dev_abs, dev_abs)
                with np.errstate(invalid='ignore'):
                    norm = (clipped + dev_abs) / (2 * dev_abs)
                norm = np.clip(norm, 0, 1)
                norm = np.where(np.isfinite(norm), norm, 0.5)
                r_ch = np.clip((norm - 0.5) * 2 * 255, 0, 255).astype(np.uint8)
                g_ch = (255 - np.abs((norm - 0.5) * 2 * 255)).astype(np.uint8)
                b_ch = np.clip((0.5 - norm) * 2 * 255, 0, 255).astype(np.uint8)
                rgb[..., 0] = r_ch
                rgb[..., 1] = g_ch
                rgb[..., 2] = b_ch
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
    if deviation_mode == "ratio":
        lines = [
            f"anchor (p{stats['anchor_pct']}) = {stats['anchor_subject']:.3f}",
            f"brain {stats['brain_ml']:.0f} mL | deep WM {stats['deep_wm_ml']:.0f} mL",
            f"mean deviation ratio: {stats['mean_dev']:.3f} | "
            f"pct brain below atlas ratio=1: {stats['pct_below']:.1f}%",
        ]
    else:
        lines = [
            f"anchor (p{stats['anchor_pct']}) = {stats['anchor_subject']:.3f}",
            f"brain {stats['brain_ml']:.0f} mL | deep WM {stats['deep_wm_ml']:.0f} mL",
            f"mean deviation: {stats['mean_dev']:.3f} | "
            f"pct brain below atlas: {stats['pct_below']:.1f}%",
        ]
    for i, line in enumerate(lines):
        dr.text((10, y + 14 * i), line, fill="white")
    canvas.save(fname)
    print(f"wrote {fname}")


def main():
    ap = argparse.ArgumentParser(
        description="Deviation-from-atlas myelin mapping (true MWF atlas)"
    )
    ap.add_argument("--ratio", required=True,
                    help="Subject T1/T2 ratio NIfTI")
    ap.add_argument("--wm", default=None,
                    help="Subject WM mask NIfTI (optional; if omitted, whole "
                         "brain p95 is used as anchor)")
    ap.add_argument("--brain", required=True, help="Subject brain mask NIfTI")
    ap.add_argument("--atlas", required=True,
                    help="Myelin water atlas NIfTI (already in MNI space)")
    ap.add_argument("--anchor-pct", type=float, default=95.0,
                    help="Percentile for anchor within deep WM (default 95)")
    ap.add_argument("--anchor-erode-mm", type=float, default=3.0,
                    help="Erosion mm for deep WM mask (default 3)")
    ap.add_argument("--smooth-fwhm", type=float, default=0.0,
                    help="Gaussian smoothing FWHM in mm for deviation map "
                         "(default 0 = no smoothing)")
    ap.add_argument("--deviation-mode", default="subtract",
                    choices=["subtract", "ratio"],
                    help="Deviation mode: 'subtract' = subject_norm - atlas_norm "
                         "(default), 'ratio' = subject_norm / atlas_norm")
    ap.add_argument("--out", default="./deviation_out", help="output directory")
    ap.add_argument("--name", default="pair", help="output name prefix")
    args = ap.parse_args()

    out = args.out
    os.makedirs(out, exist_ok=True)

    # ---- load subject images
    ratio_im = load_sitk(args.ratio)
    brain_im = load_sitk(args.brain)

    ratio_a = sitk_to_np(ratio_im)
    brain_a = sitk_to_np(brain_im) > 0.5
    spacing = ratio_im.GetSpacing()
    spacing_zyx = (spacing[2], spacing[1], spacing[0])
    vox_ml = float(np.prod(spacing)) / 1000.0

    # Optional WM mask for anchoring (if omitted, whole-brain p95 is used
    # which naturally selects high-ratio WM voxels)
    if args.wm and os.path.isfile(args.wm):
        wm_im = load_sitk(args.wm)
        wm_a = sitk_to_np(wm_im) > 0.5
        use_wm_mask = True
    else:
        wm_a = brain_a.copy()  # use whole brain as anchor mask
        use_wm_mask = False

    # ---- load atlas (already in MNI space)
    atlas_im = load_sitk(args.atlas)
    atlas_a = sitk_to_np(atlas_im)
    atlas_spacing = atlas_im.GetSpacing()
    atlas_spacing_zyx = (atlas_spacing[2], atlas_spacing[1], atlas_spacing[0])
    atlas_brain = atlas_a > 0  # nonzero voxels = brain
    atlas_wm = atlas_a > np.percentile(atlas_a[atlas_a > 0], 50)  # rough WM mask

    # ---- anchor + normalization on subject's native grid
    anchor_subj, deep_wm_subj = compute_anchor(ratio_a, wm_a, brain_a,
                                                anchor_pct=args.anchor_pct,
                                                spacing_zyx=spacing_zyx)
    ratio_subj_norm = normalize_ratio(ratio_a, anchor_subj, wm_a, brain_a)

    # ---- register subject ratio + brain to atlas (MNI) space
    tx_ratio = rigid_register(ratio_im, atlas_im)
    tx_brain = rigid_register(brain_im, atlas_im)

    # ---- resample to atlas/MNI space
    ratio_subj_mni = resample_image(ratio_im, atlas_im, tx_ratio,
                                    interpolator=sitk.sitkLinear)
    brain_mni = resample_image(brain_im, atlas_im, tx_brain,
                               interpolator=sitk.sitkNearestNeighbor,
                               default=0, pixeltype=sitk.sitkFloat32) > 0.5

    ratio_subj_mni_a = sitk_to_np(ratio_subj_mni)
    brain_mni_a = sitk_to_np(brain_mni) > 0.5

    # Resample WM mask to MNI if available (for anchoring reference)
    if use_wm_mask:
        wm_mni = resample_image(wm_im, atlas_im, tx_wm,
                                interpolator=sitk.sitkNearestNeighbor,
                                default=0, pixeltype=sitk.sitkFloat32) > 0.5
        wm_mni_a = sitk_to_np(wm_mni) > 0.5
    else:
        wm_mni_a = brain_mni_a.copy()

    # ---- anchor + normalization in MNI space
    mni_spacing = atlas_im.GetSpacing()
    mni_spacing_zyx = (mni_spacing[2], mni_spacing[1], mni_spacing[0])
    anchor_subj_mni, deep_wm_subj_mni = compute_anchor(
        ratio_subj_mni_a, wm_mni_a, brain_mni_a,
        anchor_pct=args.anchor_pct,
        spacing_zyx=mni_spacing_zyx)
    ratio_subj_mni_norm = normalize_ratio(ratio_subj_mni_a, anchor_subj_mni,
                                           wm_mni_a, brain_mni_a)

    # Anchor atlas to its own deep-WM p95
    anchor_atlas, deep_wm_atlas = compute_anchor(atlas_a, atlas_wm, atlas_brain,
                                                  anchor_pct=args.anchor_pct,
                                                  spacing_zyx=atlas_spacing_zyx)
    atlas_norm = normalize_ratio(atlas_a, anchor_atlas, atlas_wm, atlas_brain)

    # ---- deviation in MNI space
    deviation_mni = np.zeros_like(ratio_subj_mni_norm)
    deviation_mni[~brain_mni_a] = np.nan
    valid = brain_mni_a & atlas_brain
    if args.deviation_mode == "ratio":
        # subject_norm / atlas_norm : >1 = more myelin than atlas, <1 = less
        atlas_norm_safe = np.where(atlas_norm > 0, atlas_norm, np.nan)
        deviation_mni[valid] = (ratio_subj_mni_norm[valid] /
                                atlas_norm_safe[valid])
    else:
        # subject_norm - atlas_norm
        deviation_mni[valid] = (ratio_subj_mni_norm[valid] - atlas_norm[valid])

    # Smooth deviation in MNI space
    deviation_mni = smooth_deviation(deviation_mni, wm_mni_a, brain_mni_a,
                                     mni_spacing_zyx,
                                     fwhm_mm=args.smooth_fwhm)

    # ---- resample deviation back to original subject grid
    dev_mni_im = sitk.GetImageFromArray(np.asarray(deviation_mni,
                                                   dtype=np.float32))
    dev_mni_im.CopyInformation(atlas_im)
    dev_orig = resample_image(dev_mni_im, ratio_im, sitk.Transform(),
                              interpolator=sitk.sitkLinear,
                              default=np.nan, pixeltype=sitk.sitkFloat32)
    deviation_orig = sitk_to_np(dev_orig)
    deviation_orig[~brain_a] = np.nan

    # ---- stats (on MNI-space brain overlap)
    dev_vals = deviation_mni[brain_mni_a & atlas_brain]
    dev_vals = dev_vals[np.isfinite(dev_vals)]
    if args.deviation_mode == "ratio":
        below_thresh = 1.0
        pct_below = float((dev_vals < below_thresh).mean() * 100) \
            if dev_vals.size else None
        mean_dev = round(float(np.median(dev_vals)), 4) if dev_vals.size else None
        std_dev = round(float(np.std(dev_vals)), 4) if dev_vals.size else None
    else:
        below_thresh = 0.0
        pct_below = float((dev_vals < below_thresh).mean() * 100) \
            if dev_vals.size else None
        mean_dev = round(float(np.median(dev_vals)), 4) if dev_vals.size else None
        std_dev = round(float(np.std(dev_vals)), 4) if dev_vals.size else None
    stats = {
        "ratio": args.ratio,
        "atlas": args.atlas,
        "anchor_pct": args.anchor_pct,
        "anchor_subject": round(anchor_subj, 4),
        "anchor_subject_mni": round(anchor_subj_mni, 4),
        "anchor_atlas": round(anchor_atlas, 4),
        "deep_wm_ml": round(float(deep_wm_subj.sum() * vox_ml), 1),
        "brain_ml": round(float(brain_a.sum() * vox_ml), 1),
        "wm_ml": round(float(wm_a.sum() * vox_ml), 1) if use_wm_mask else None,
        "wm_ml_mni": round(float(wm_mni_a.sum()
                    * float(np.prod(atlas_spacing)) / 1000.0), 1)
                    if use_wm_mask else None,
        "has_mni": True,
        "mni_registered": True,
        "deviation_mode": args.deviation_mode,
        "mean_dev": mean_dev,
        "std_dev": std_dev,
        "pct_below": round(pct_below, 1) if pct_below is not None else None,
    }
    print(f"subject anchor p{args.anchor_pct} = {anchor_subj:.3f}")
    print(f"subject anchor (MNI) = {anchor_subj_mni:.3f}")
    print(f"atlas anchor p{args.anchor_pct} = {anchor_atlas:.3f}")
    print(f"anchor mask voxels = {stats['deep_wm_ml']:.0f} mL")
    if args.deviation_mode == "ratio":
        print(f"mean deviation (ratio) = {stats['mean_dev']:.3f}")
        print(f"pct brain below atlas ratio=1 = {stats['pct_below']:.1f}%")
    else:
        print(f"mean deviation = {stats['mean_dev']:.3f}")
        print(f"pct brain below atlas = {stats['pct_below']:.1f}%")

    # ---- save outputs
    def save(name, arr, ref_im_obj=None):
        target_ref = ref_im_obj if ref_im_obj is not None else ratio_im
        write_sitk(arr, target_ref, os.path.join(out, name))

    save(f"ratio_norm_{args.name}.nii.gz", ratio_subj_norm)
    save(f"deviationmapmni_{args.name}.nii.gz", deviation_mni,
         ref_im_obj=atlas_im)
    save(f"deviationmaporig_{args.name}.nii.gz", deviation_orig)
    save(f"deepwm_{args.name}.nii.gz", deep_wm_subj.astype(np.float32))

    with open(os.path.join(out, "report.json"), "w") as f:
        json.dump(stats, f, indent=2)

    make_qc(os.path.join(out, f"qc_deviation_{args.name}.png"),
            ratio_subj_norm, deviation_orig, wm_a, brain_a, stats,
            f"{args.name}: myelin deviation vs atlas (anchor p{args.anchor_pct}"
            f" = {anchor_subj:.2f})",
            deviation_mode=args.deviation_mode)
    print(f"done: {out}")


if __name__ == "__main__":
    main()
