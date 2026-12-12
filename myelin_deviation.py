#!/usr/bin/env python3
"""
Deviation-from-atlas myelin mapping (relative myelin index).

Takes a T1w/T2w ratio map, anchors it to the subject's own high-myelin WM
(95th percentile within deep WM), then compares against a reference myelin
atlas to produce a voxel-wise deviation map.

Both subject and comparator (reference ratio) volumes are rigidly registered
to MNI152 space before deviation computation, so the comparison happens in
a common anatomical space.

Usage
-----
    python myelin_deviation.py \
        --ratio ratio_pair.nii.gz \
        --wm wm_pair.nii.gz \
        --brain brainmask.nii.gz \
        --reference-ratio ref_ratio.nii.gz \
        --mni MNI152_T1_2mm.nii.gz \
        [--anchor-pct 95] [--anchor-erode-mm 3] \
        [--smooth-fwhm 4] [--out OUTDIR] [--name pair]

Outputs
-------
ratio_norm_<name>.nii.gz     Subject ratio normalized by anchor (WM anchor ≈ 1)
deviationmapmni_<name>.nii.gz   Deviation map in MNI space (subject − reference)
deviationmaporig_<name>.nii.gz  Deviation map resampled back to original ratio grid
deepwm_<name>.nii.gz         Deep WM mask used for anchoring
qc_deviation_<name>.png      Ratio norm + deviation QC montage
report.json                  Numeric stats

Notes
-----
This produces a RELATIVE myelin index, not absolute myelin %.
Deviation = subject_ratio_norm − reference_ratio_norm.
Negative values (blue) = subject has lower myelin than reference.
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
    """Normalize ratio so anchor ≈ 1.0."""
    # Ensure shapes match (handle resampling mismatches)
    if ratio.shape != brain.shape:
        ratio_im = sitk.GetImageFromArray(ratio.astype(np.float32))
        brain_im = sitk.GetImageFromArray(brain.astype(np.uint8))
        # Resample brain to match ratio grid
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
                sl = np.flipud(fn(arr).T)
                rgb = np.zeros((sl.shape[0], sl.shape[1], 3), dtype=np.uint8)
                valid = np.isfinite(sl)
                clipped = np.clip(sl, -dev_abs, dev_abs)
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
    lines = [
        f"anchor (p{stats['anchor_pct']}) = {stats['anchor_subject']:.3f}",
        f"brain {stats['brain_ml']:.0f} mL | WM {stats['wm_ml']:.0f} | "
        f"deep WM {stats['deep_wm_ml']:.0f} mL",
        f"mean deviation: {stats['mean_dev']:.3f} | "
        f"pct WM below ref: {stats['pct_below']:.1f}%",
        f"MNI registration: {'yes' if stats['mni_registered'] else 'no'}",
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
    ap.add_argument("--ratio", required=True, help="T1/T2 ratio NIfTI (subject)")
    ap.add_argument("--wm", required=True, help="WM mask NIfTI")
    ap.add_argument("--brain", required=True, help="brain mask NIfTI")
    ap.add_argument("--reference-ratio", required=True,
                    help="Reference/comparator ratio NIfTI (registered to MNI with subject)")
    ap.add_argument("--mni", required=True, help="MNI152 template NIfTI for registration space")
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

    # ---- load subject images
    ratio_im = load_sitk(args.ratio)
    wm_im = load_sitk(args.wm)
    brain_im = load_sitk(args.brain)
    ref_im = load_sitk(args.reference_ratio)
    mni_im = load_sitk(args.mni)

    ratio_a = sitk_to_np(ratio_im)
    wm_a = sitk_to_np(wm_im) > 0.5
    brain_a = sitk_to_np(brain_im) > 0.5
    ref_a = sitk_to_np(ref_im)
    spacing = ratio_im.GetSpacing()
    spacing_zyx = (spacing[2], spacing[1], spacing[0])
    vox_ml = float(np.prod(spacing)) / 1000.0

    # ---- rigid register subject ratio + WM + brain to MNI
    tx_subj_ratio = rigid_register(ratio_im, mni_im)
    tx_subj_wm = rigid_register(wm_im, mni_im)
    tx_subj_brain = rigid_register(brain_im, mni_im)

    # ---- rigid register reference ratio to MNI
    tx_ref_ratio = rigid_register(ref_im, mni_im)

    # ---- resample to MNI space
    mni_grid = mni_im
    ratio_subj_mni = resample_image(ratio_im, mni_grid, tx_subj_ratio,
                                    interpolator=sitk.sitkLinear)
    wm_mni = resample_image(wm_im, mni_grid, tx_subj_wm,
                            interpolator=sitk.sitkNearestNeighbor,
                            default=0, pixeltype=sitk.sitkFloat32) > 0.5
    brain_mni = resample_image(brain_im, mni_grid, tx_subj_brain,
                               interpolator=sitk.sitkNearestNeighbor,
                               default=0, pixeltype=sitk.sitkFloat32) > 0.5
    ref_norm_mni = resample_image(ref_im, mni_grid, tx_ref_ratio,
                                  interpolator=sitk.sitkLinear)

    ratio_subj_mni_a = sitk_to_np(ratio_subj_mni)
    wm_mni_a = sitk_to_np(wm_mni) > 0.5
    brain_mni_a = sitk_to_np(brain_mni) > 0.5
    ref_norm_mni_a = sitk_to_np(ref_norm_mni)

    # Ensure all MNI-space arrays have identical shape
    target_shape = ratio_subj_mni_a.shape
    for arr_name, arr_var in [("wm", "wm_mni_a"), ("brain", "brain_mni_a"),
                               ("ref", "ref_norm_mni_a")]:
        arr = locals()[arr_var]
        if arr.shape != target_shape:
            arr_im = sitk.GetImageFromArray(arr.astype(np.float32))
            arr_im.CopyInformation(mni_grid)
            arr_res = sitk.Resample(arr_im, ratio_subj_mni,
                                    sitk.Transform(),
                                    interpolator=sitk.sitkNearestNeighbor,
                                    default=0, pixeltype=sitk.sitkFloat32)
            arr = sitk.GetArrayFromImage(arr_res)
            if arr_name == "wm":
                wm_mni_a = arr > 0.5
            elif arr_name == "brain":
                brain_mni_a = arr > 0.5
            else:
                ref_norm_mni_a = arr

    # ---- anchor + normalization in MNI space (each to its own deep-WM p95)
    anchor_subj_mni, deep_wm_subj_mni = compute_anchor(
        ratio_subj_mni_a, wm_mni_a, brain_mni_a,
        anchor_pct=args.anchor_pct,
        spacing_zyx=(mni_grid.GetSpacing()[2], mni_grid.GetSpacing()[1],
                     mni_grid.GetSpacing()[0]))
    ratio_subj_mni_norm = normalize_ratio(ratio_subj_mni_a, anchor_subj_mni,
                                           wm_mni_a, brain_mni_a)

    anchor_ref_mni, deep_wm_ref_mni = compute_anchor(
        ref_norm_mni_a, wm_mni_a, brain_mni_a,
        anchor_pct=args.anchor_pct,
        spacing_zyx=(mni_grid.GetSpacing()[2], mni_grid.GetSpacing()[1],
                     mni_grid.GetSpacing()[0]))
    ref_norm_mni_norm = normalize_ratio(ref_norm_mni_a, anchor_ref_mni,
                                         wm_mni_a, brain_mni_a)

    # ---- also compute subject anchor on original grid for reference
    anchor_subj_orig, deep_wm_subj = compute_anchor(ratio_a, wm_a, brain_a,
                                                     anchor_pct=args.anchor_pct,
                                                     spacing_zyx=spacing_zyx)
    ratio_subj_norm = normalize_ratio(ratio_a, anchor_subj_orig, wm_a, brain_a)

    # ---- deviation in MNI space
    deviation_mni = np.zeros_like(ratio_subj_mni_norm)
    deviation_mni[~brain_mni_a] = np.nan
    valid = wm_mni_a & brain_mni_a
    deviation_mni[valid] = ratio_subj_mni_norm[valid] - ref_norm_mni_norm[valid]

    # Smooth deviation in MNI space
    mni_spacing = mni_grid.GetSpacing()
    mni_spacing_zyx = (mni_spacing[2], mni_spacing[1], mni_spacing[0])
    deviation_mni = smooth_deviation(deviation_mni, wm_mni_a, brain_mni_a,
                                     mni_spacing_zyx,
                                     fwhm_mm=args.smooth_fwhm)

    # ---- resample deviation back to original grid
    dev_mni_im = sitk.GetImageFromArray(np.asarray(deviation_mni, dtype=np.float32))
    dev_mni_im.CopyInformation(mni_grid)
    dev_orig = resample_image(dev_mni_im, ratio_im, sitk.Transform(),
                              interpolator=sitk.sitkLinear,
                              default=np.nan, pixeltype=sitk.sitkFloat32)
    deviation_orig = sitk_to_np(dev_orig)
    # Restore NaN outside brain
    deviation_orig[~brain_a] = np.nan

    # ---- also compute subject anchor on original grid for reference
    anchor_subj, deep_wm_subj = compute_anchor(ratio_a, wm_a, brain_a,
                                                anchor_pct=args.anchor_pct,
                                                spacing_zyx=spacing_zyx)
    ratio_subj_norm = normalize_ratio(ratio_a, anchor_subj, wm_a, brain_a)

    # ---- stats (on MNI-space WM)
    dev_vals = deviation_mni[wm_mni_a & brain_mni_a]
    dev_vals = dev_vals[np.isfinite(dev_vals)]
    stats = {
        "ratio": args.ratio,
        "reference_ratio": args.reference_ratio,
        "mni_template": args.mni,
        "anchor_pct": args.anchor_pct,
        "anchor_subject": round(anchor_subj, 4),
        "anchor_reference": round(anchor_ref_mni, 4),
        "anchor_subject_mni": round(anchor_subj_mni, 4),
        "anchor_reference_mni": round(anchor_ref_mni, 4),
        "deep_wm_ml": round(float(deep_wm_subj.sum() * vox_ml), 1),
        "brain_ml": round(float(brain_a.sum() * vox_ml), 1),
        "wm_ml": round(float(wm_a.sum() * vox_ml), 1),
        "wm_ml_mni": round(float(wm_mni_a.sum() * float(np.prod(mni_grid.GetSpacing()))/1000.0), 1),
        "has_mni": True,
        "mni_registered": True,
        "mean_dev": round(float(np.median(dev_vals)), 4) if dev_vals.size else None,
        "std_dev": round(float(np.std(dev_vals)), 4) if dev_vals.size else None,
        "pct_below": round(float((dev_vals < 0).mean() * 100), 1) if dev_vals.size else None,
    }
    print(f"subject anchor p{args.anchor_pct} = {anchor_subj:.3f}")
    print(f"reference anchor p{args.anchor_pct} = {anchor_ref_mni:.3f}")
    print(f"subject anchor (MNI) = {anchor_subj_mni:.3f}")
    print(f"reference anchor (MNI) = {anchor_ref_mni:.3f}")
    print(f"deep WM = {stats['deep_wm_ml']:.0f} mL")
    print(f"mean deviation = {stats['mean_dev']:.3f}")
    print(f"pct WM below reference = {stats['pct_below']:.1f}%")

    # ---- save outputs
    def save(name, arr, ref_im_obj=None):
        target_ref = ref_im_obj if ref_im_obj is not None else ratio_im
        write_sitk(arr, target_ref, os.path.join(out, name))

    save(f"ratio_norm_{args.name}.nii.gz", ratio_subj_norm)
    save(f"ratio_norm_mni_{args.name}.nii.gz", ratio_subj_mni_norm,
         ref_im_obj=mni_grid)
    save(f"deviationmapmni_{args.name}.nii.gz", deviation_mni,
         ref_im_obj=mni_grid)
    save(f"deviationmaporig_{args.name}.nii.gz", deviation_orig)
    save(f"deepwm_{args.name}.nii.gz", deep_wm_subj.astype(np.float32))

    with open(os.path.join(out, "report.json"), "w") as f:
        json.dump(stats, f, indent=2)

    make_qc(os.path.join(out, f"qc_deviation_{args.name}.png"),
            ratio_subj_norm, deviation_orig, wm_a, brain_a, stats,
            f"{args.name}: myelin deviation (anchor p{args.anchor_pct} = {anchor_subj:.2f})")
    print(f"done: {out}")


if __name__ == "__main__":
    main()
