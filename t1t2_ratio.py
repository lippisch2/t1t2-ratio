#!/usr/bin/env python3
"""
T1w/T2w ratio map (Glasser-style relative myelin proxy).

Usage
-----
    python t1t2_ratio.py --t1 t1.nii.gz --t2 t2.nii.gz \
        [--flair flair.nii.gz] [--grid ref.nii.gz] \
        [--out out_dir] [--name pair]

Inputs
------
--t1   T1-weighted NIfTI (required)
--t2   T2-weighted NIfTI (required)
--flair FLAIR NIfTI for brain masking (optional; T2 used if omitted)
--grid Reference grid NIfTI for output space (optional; T2 grid used if omitted)

Outputs (in --out)
------------------
ratio_<name>.nii.gz   T1/T2 ratio (WM median = 1)
ratio_<name>_raw.nii.gz uncorrected ratio
t1_on_grid.nii.gz     T1 resampled to grid
t2_on_grid.nii.gz     T2 on grid
brainmask.nii.gz      brain mask on grid
wm.nii.gz, gm.nii.gz, csf.nii.gz  tissue masks
qc_<name>.png         3x3 T1/T2/ratio montage
report.json           numeric stats

Notes
-----
This is a RELATIVE myelin proxy, not quantitative MWF/MWC.  True myelin
water fraction requires multi-echo T2 decay data, which single T1w/T2w
scans cannot provide.
"""
import argparse
import json
import os
import shutil
import subprocess
import sys

import numpy as np
import nibabel as nib
import SimpleITK as sitk
from PIL import Image, ImageDraw
from scipy import ndimage
from scipy.cluster.vq import kmeans2


# ---------------------------------------------------------------------------
def log(msg):
    print(msg, flush=True)


def fail(msg):
    print(f"ERROR: {msg}", file=sys.stderr, flush=True)
    sys.exit(1)


def load_sitk(path):
    if not os.path.isfile(path):
        fail(f"input not found: {path}")
    return sitk.Cast(sitk.ReadImage(path), sitk.sitkFloat32)


def resample(moving, ref, tx=None, interpolator=sitk.sitkLinear, default=0.0,
             pixeltype=None):
    if tx is None:
        tx = sitk.Transform()
    if pixeltype is None:
        pixeltype = moving.GetPixelID()
    return sitk.Resample(moving, ref, tx, interpolator, default, pixeltype)


def sitk_to_np(im):
    return sitk.GetArrayFromImage(im)  # (z, y, x)


def np_to_sitk(arr, ref):
    im = sitk.GetImageFromArray(np.ascontiguousarray(arr, dtype=np.float32))
    im.CopyInformation(ref)
    return im


def write_sitk(arr, ref, path):
    sitk.WriteImage(np_to_sitk(arr, ref), path)


def gradient_ncc(a, b, mask, spacing_zyx):
    """Gradient-magnitude NCC inside mask (contrast-direction agnostic)."""
    sig = [max(1.0 / s, 0.5) for s in spacing_zyx]
    ga = ndimage.gaussian_gradient_magnitude(a, sigma=sig)
    gb = ndimage.gaussian_gradient_magnitude(b, sigma=sig)
    m = mask.astype(bool)
    if m.sum() < 100:
        return float("nan")
    x = ga[m] - ga[m].mean()
    y = gb[m] - gb[m].mean()
    d = np.sqrt((x * x).sum() * (y * y).sum())
    return float((x * y).sum() / d) if d > 0 else float("nan")


# ---------------------------------------------------------------------------
def brain_mask_morphological(a, spacing_zyx, vox_ml):
    """Fallback brain mask: head mask -> modest erode -> largest CC -> dilate."""
    nz = a[a > 0]
    if nz.size == 0:
        fail("no nonzero voxels in input; cannot build mask")
    thr = np.percentile(nz, 74)
    head = ndimage.binary_fill_holes(
        ndimage.binary_opening(a > thr, iterations=2)
    )
    lab, k = ndimage.label(head)
    if k == 0:
        fail("head masking failed")
    sz = ndimage.sum(head, lab, range(1, k + 1))
    head = lab == (np.argmax(sz) + 1)
    head = ndimage.binary_closing(head, iterations=2)
    # erode to strip scalp/skull
    d = ndimage.distance_transform_edt(head, sampling=spacing_zyx)
    core = d > 6.0
    lab, k = ndimage.label(core)
    if k > 0:
        sz = ndimage.sum(core, lab, range(1, k + 1))
        core = lab == (np.argmax(sz) + 1)
    else:
        core = head
    # dilate back slightly, fill holes
    dd = ndimage.distance_transform_edt(~core, sampling=spacing_zyx)
    m = (dd <= 4.0) & head
    m = ndimage.binary_fill_holes(ndimage.binary_closing(m, iterations=2))
    return m


def csf_mask_from_t1_t2(brain, t1a, t2a):
    """CSF: dark on T1/MPRAGE (first arg) within brain."""
    t1b = t1a[brain]
    t1_thr = np.percentile(t1b, 20)
    csf = brain & (t1a < t1_thr)
    # light cleanup only
    csf = ndimage.binary_opening(csf, iterations=1)
    csf = ndimage.binary_fill_holes(csf)
    return csf


def brain_mask_deepbet(t1_path, out_path):
    exe = shutil.which("deepbet")
    if exe is None:
        return None
    try:
        subprocess.run(
            [exe, "-i", t1_path, "-o", out_path, "--no-gpu"],
            check=True, capture_output=True, timeout=1800,
        )
        return out_path if os.path.isfile(out_path) else None
    except Exception as e:  # noqa: BLE001
        log(f"[mask] deepbet failed: {e}")
        return None


def brain_mask_deepbet_native(mask_im, out_dir):
    """Run deepbet on a SimpleITK image and return the boolean brain mask.

    Saves the image to a temp NIfTI, runs deepbet CLI, loads the mask output,
    and returns a boolean numpy array in the image's native grid.  Returns
    None if deepbet is unavailable or fails.
    """
    exe = shutil.which("deepbet")
    if exe is None:
        log("[mask] deepbet not found; using morphological fallback")
        return None
    tmp_img = os.path.join(out_dir, "_deepbet_input.nii.gz")
    tmp_out = os.path.join(out_dir, "_deepbet_output")
    try:
        sitk.WriteImage(mask_im, tmp_img)
        subprocess.run(
            [exe, "-i", tmp_img, "-o", tmp_out, "--no-gpu"],
            check=True, capture_output=True, timeout=1800,
        )
        mask_path = tmp_out + "_mask.nii.gz"
        if not os.path.isfile(mask_path):
            log(f"[mask] deepbet output not found: {mask_path}")
            return None
        mask_im_out = sitk.ReadImage(mask_path)
        mask_arr = sitk.GetArrayFromImage(mask_im_out) > 0.5
        log(f"[mask] deepbet succeeded: {int(mask_arr.sum())} voxels")
        return mask_arr
    except Exception as e:  # noqa: BLE001
        log(f"[mask] deepbet failed: {e}")
        return None


# ---------------------------------------------------------------------------
def classify(t1n, t2n, brain, n_classes=3):
    """k-means tissue classification from normalised T1/T2 in brain.

    Returns labels (brain voxel order): 0 = WM, 1 = GM, 2 = CSF (if n_classes=3).
    """
    v1 = t1n[brain].astype(np.float64)
    v2 = t2n[brain].astype(np.float64)
    iqr1 = np.percentile(v1, 75) - np.percentile(v1, 25) + 1e-9
    iqr2 = np.percentile(v2, 75) - np.percentile(v2, 25) + 1e-9
    z1 = (v1 - np.median(v1)) / iqr1
    z2 = (v2 - np.median(v2)) / iqr2
    score = z1 - z2  # WM high, CSF low
    feats = np.stack([z1, z2], axis=1)
    if n_classes == 2:
        q = np.percentile(score, [25, 75])
    else:
        q = np.percentile(score, [10, 50, 90])
    cent = np.stack([feats[np.argmin(np.abs(score - qi))] for qi in q])
    _, lab = kmeans2(feats, np.asarray(cent, float), minit="matrix",
                     seed=0, iter=100)
    sizes = np.bincount(lab, minlength=n_classes)
    if (sizes < 100).any():
        if n_classes == 2:
            lab = np.digitize(score, np.percentile(score, [50])).astype(np.int64)
        else:
            lab = np.digitize(score, np.percentile(score, [25, 65])).astype(np.int64)
    med = np.array([np.median(score[lab == k]) for k in range(n_classes)])
    rank = np.empty(n_classes, int)
    rank[np.argsort(med)[::-1]] = np.arange(n_classes)
    lab = rank[lab]
    ratio = v1 / np.clip(v2, 1e-3, None)
    return lab, ratio


# ---------------------------------------------------------------------------
def norm_pct(a, p=(1, 99)):
    lo, hi = np.percentile(a, p)
    return np.clip((a - lo) / max(hi - lo, 1e-6), 0, 1)


def hot_lut(v8):
    r = v8
    g = np.clip(v8.astype(np.int16) * 2 - 100, 0, 255).astype(np.uint8)
    b = np.clip(v8.astype(np.int16) * 4 - 400, 0, 255).astype(np.uint8)
    return np.dstack([r, g, b])


def make_qc(fname, t1, t2, ratio, brain, stats, title):
    zz = int(np.argmax(brain.sum(axis=(0, 1))))
    yy = int(np.argmax(brain.sum(axis=(0, 2))))
    xx = int(np.argmax(brain.sum(axis=(1, 2))))
    views = [
        ("axial", lambda a: np.flipud(a[:, :, zz].T)),
        ("coronal", lambda a: np.flipud(a[:, yy, :].T)),
        ("sagittal", lambda a: np.flipud(a[xx, :, :].T)),
    ]
    rows = [("T1w", t1, False), ("T2w", t2, False), ("T1/T2", ratio, True)]
    tile, pad = 320, 24
    canvas = Image.new("RGB", (3 * tile + 32, 3 * (tile + pad) + 90), "black")
    dr = ImageDraw.Draw(canvas)
    dr.text((10, 8), title, fill="white")
    for r, (lab, arr, is_ratio) in enumerate(rows):
        for c, (vname, fn) in enumerate(views):
            v = norm_pct(fn(arr), (2, 98) if is_ratio else (1, 99))
            v8 = (v * 255).astype(np.uint8)
            rgb = hot_lut(v8) if is_ratio else np.dstack([v8, v8, v8])
            im = Image.fromarray(rgb).resize((tile, tile), Image.BILINEAR)
            x, y = 8 + c * (tile + 8), 40 + r * (tile + pad)
            canvas.paste(im, (x, y))
            dr.text((x + 5, y + 3), f"{lab} {vname}", fill="yellow")
    y = 40 + 3 * (tile + pad) + 6
    txt = (
        f"brain {stats['brain_ml']:.0f} mL | WM {stats['wm_ml']:.0f} | "
        f"GM {stats['gm_ml']:.0f} | CSF {stats['csf_ml']:.0f} mL\n"
        f"ratio median  WM {stats['wm_ratio']:.3f}  GM {stats['gm_ratio']:.3f}  "
        f"CSF {stats['csf_ratio']:.3f}   WM/GM {stats['wm_gm']:.2f}\n"
        f"grid {stats['grid']}, rigid={stats['rigid']}, mask={stats['mask_src']}"
    )
    for i, line in enumerate(txt.split("\n")):
        dr.text((10, y + 14 * i), line, fill="white")
    canvas.save(fname)
    log(f"wrote {fname}")


# ---------------------------------------------------------------------------
def median_of(a, m):
    v = a[m]
    v = v[np.isfinite(v)]
    return float(np.median(v)) if v.size else float("nan")


def iqr_of(a, m):
    v = a[m]
    v = v[np.isfinite(v)]
    return np.percentile(v, [25, 75]) if v.size else np.array([np.nan, np.nan])


def _rigid_register(moving, fixed):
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
    ang = np.degrees(np.array(tx.GetParameters()[:3]))
    tr = np.array(tx.GetParameters()[3:])
    log(f"[reg] rigid: MI={reg.GetMetricValue():.5f} "
        f"rot_deg={np.round(ang, 2).tolist()} trans_mm={np.round(tr, 2).tolist()}")
    return tx


# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description="T1w/T2w ratio map")
    ap.add_argument("--t1", required=True, help="T1-weighted NIfTI")
    ap.add_argument("--t2", required=True, help="T2-weighted NIfTI")
    ap.add_argument("--flair", default=None, help="FLAIR for masking (optional)")
    ap.add_argument("--grid", default=None, help="Reference grid NIfTI (optional)")
    ap.add_argument("--maskgrid", default=None, help="High-res image for masking/grid (optional, e.g. MPRAGE)")
    ap.add_argument("--no-deepbet", action="store_true",
                    help="Do not use deepbet; fall back to morphological masking")
    ap.add_argument("--out", default="./t1t2_out", help="output directory")
    ap.add_argument("--name", default="pair", help="output name prefix")
    args = ap.parse_args()

    out = args.out
    os.makedirs(out, exist_ok=True)

    t1_im = load_sitk(args.t1)
    t2_im = load_sitk(args.t2)

    # analysis grid: default to T1 (native 2D grid avoids destructive
    # interpolation of thick 2D slices into a thin 3D grid)
    if args.grid:
        ref = load_sitk(args.grid)
        grid_src = "grid"
    else:
        ref = t1_im
        grid_src = "t1"
    ref_np = sitk_to_np(ref)
    sp = ref.GetSpacing()           # x, y, z mm
    spacing_zyx = (sp[2], sp[1], sp[0])
    vox_ml = float(np.prod(sp)) / 1000.0

    # masking image: prefer --maskgrid, fall back to T1.
    # (grid is for computation only; don't use a thin 3D grid
    #  for masking thick 2D data)
    if args.maskgrid:
        mask_im = load_sitk(args.maskgrid)
        mask_src_name = "maskgrid"
    else:
        mask_im = t1_im
        mask_src_name = "t1"

    # ---- rigid registration to grid ---------------------------------------
    tx_t1 = None
    tx_t2 = None
    tx_mask = None
    rigid_used = False
    if grid_src == "t1":
        # grid == T1: register T2 -> T1
        if not np.array_equal(t2_im.GetSize(), t1_im.GetSize()) or \
           not np.allclose(t2_im.GetSpacing(), t1_im.GetSpacing()):
            tx_t2 = _rigid_register(t2_im, t1_im)
            rigid_used = True
        t1_g = t1_im
        t2_g = resample(t2_im, ref, tx_t2)
        # resample mask image to T1 grid
        if args.maskgrid:
            tx_mask = _rigid_register(mask_im, t1_im)
            mask_g = resample(mask_im, ref, tx_mask)
        else:
            mask_g = mask_im
    else:
        # separate grid: register T1, T2, and mask to it
        tx_t1 = _rigid_register(t1_im, ref)
        tx_t2 = _rigid_register(t2_im, ref)
        tx_mask = _rigid_register(mask_im, ref)
        rigid_used = True
        t1_g = resample(t1_im, ref, tx_t1)
        t2_g = resample(t2_im, ref, tx_t2)
        mask_g = resample(mask_im, ref, tx_mask)

    t1a = sitk_to_np(t1_g)
    t2a = sitk_to_np(t2_g)
    mask_a = sitk_to_np(mask_g)

    # ---- brain mask: deepbet by default, morphological fallback -----------
    mask_src = "morphological" if args.no_deepbet else "deepbet"
    mask_path = os.path.join(out, "brainmask.nii.gz")

    brain_native = None
    if not args.no_deepbet:
        brain_native = brain_mask_deepbet_native(mask_im, out)
        if brain_native is None:
            mask_src = "morphological"

    if brain_native is None:
        # fallback: morphological mask on mask image's native grid
        mask_a_native = sitk_to_np(mask_im)
        mask_spacing = mask_im.GetSpacing()  # x, y, z mm
        mask_spacing_zyx = (mask_spacing[2], mask_spacing[1], mask_spacing[0])
        brain_native = brain_mask_morphological(mask_a_native, mask_spacing_zyx,
                                                float(np.prod(mask_spacing)) / 1000.0)
    brain_native = ndimage.binary_fill_holes(brain_native)

    # resample binary mask to computation grid using nearest neighbor
    mask_im_native = sitk.GetImageFromArray(brain_native.astype(np.float32))
    mask_im_native.CopyInformation(mask_im)
    brain_mask_resampled = resample(mask_im_native, ref, sitk.Transform(),
                                    interpolator=sitk.sitkNearestNeighbor,
                                    default=0, pixeltype=sitk.sitkFloat32)
    brain = sitk_to_np(brain_mask_resampled) > 0.5
    write_sitk(brain.astype(np.float32), ref, mask_path)
    log(f"[mask] source={mask_src} ({mask_src_name}) volume={brain.sum()*vox_ml:.0f} mL")

    # ---- CSF mask: dark on mask image + bright on T2, inside brain --------
    csf = csf_mask_from_t1_t2(brain, mask_a, t2a)
    log(f"[csf] volume={csf.sum()*vox_ml:.0f} mL")

    # sanity: gradient NCC between modalities inside brain
    gn = gradient_ncc(t1a, t2a, brain, spacing_zyx)
    log(f"grad-NCC(T1,T2) in brain = {gn:.3f}")

    # ---- intensity normalisation -----------------------------------------
    m1 = np.median(t1a[brain])
    m2 = np.median(t2a[brain])
    t1n = t1a / max(m1, 1e-6)
    t2n = t2a / max(m2, 1e-6)

    # ---- tissue classification: WM/GM on non-CSF brain voxels -------------
    noncsf_brain = brain & ~csf
    idx = np.argwhere(noncsf_brain)
    lab, _ = classify(t1n, t2n, noncsf_brain, n_classes=2)
    wm = np.zeros_like(brain, dtype=bool)
    gm = np.zeros_like(brain, dtype=bool)
    wm[tuple(idx.T)] = lab == 0
    gm[tuple(idx.T)] = lab == 1

    # ---- ratio ------------------------------------------------------------
    t2_floor = max(float(np.percentile(t2n[brain], 1)), 1e-6)
    t2c = np.clip(t2n, t2_floor, None)
    ratio_raw = t1n / t2c
    ratio_raw[~brain] = 0

    sigma = [max(12.0 / s, 1e-3) for s in spacing_zyx]
    sm = ndimage.gaussian_filter(ratio_raw, sigma=sigma, mode="nearest")
    ratio = ratio_raw / np.clip(sm, 1e-6, None) * np.median(sm[brain])
    ratio[~brain] = 0

    wm_med_raw = median_of(ratio, wm)
    ratio /= max(wm_med_raw, 1e-6)
    ratio[~brain] = 0
    ratio_raw_n = ratio_raw / max(wm_med_raw, 1e-6)
    ratio_raw_n[~brain] = 0
    wm_med = median_of(ratio, wm)   # post-normalisation (== 1.0)

    # ---- save -------------------------------------------------------------
    def save(name, arr):
        write_sitk(arr, ref, os.path.join(out, name))

    save(f"t1_{args.name}_on_grid.nii.gz", t1a)
    save(f"t2_{args.name}_on_grid.nii.gz", t2a)
    save(f"ratio_{args.name}_raw.nii.gz", ratio_raw_n)
    save(f"ratio_{args.name}.nii.gz", ratio)
    save(f"wm_{args.name}.nii.gz", wm.astype(np.float32))
    save(f"gm_{args.name}.nii.gz", gm.astype(np.float32))
    save(f"csf_{args.name}.nii.gz", csf.astype(np.float32))

    # ---- stats ------------------------------------------------------------
    stats = {
        "t1": args.t1,
        "t2": args.t2,
        "flair": args.flair,
        "grid": args.maskgrid or args.grid or grid_src,
        "grid_size": list(ref.GetSize()),
        "grid_spacing_mm": [round(float(x), 4) for x in sp],
        "rigid": rigid_used,
        "mask_src": mask_src,
        "grad_ncc_t1_t2": round(float(gn), 4) if gn == gn else None,
        "brain_ml": round(float(brain.sum() * vox_ml), 1),
        "wm_ml": round(float(wm.sum() * vox_ml), 1),
        "gm_ml": round(float(gm.sum() * vox_ml), 1),
        "csf_ml": round(float(csf.sum() * vox_ml), 1),
        "wm_ratio": round(wm_med, 4) if wm_med == wm_med else None,
        "gm_ratio": round(float(median_of(ratio, gm)), 4),
        "csf_ratio": round(float(median_of(ratio, csf)), 4),
        "wm_gm": round(wm_med / max(float(median_of(ratio, gm)), 1e-6), 3),
        "wm_iqr": [round(float(x), 4) for x in iqr_of(ratio, wm)],
        "gm_iqr": [round(float(x), 4) for x in iqr_of(ratio, gm)],
    }
    for k in ("brain_ml", "wm_ml", "gm_ml", "csf_ml",
              "wm_ratio", "gm_ratio", "csf_ratio", "wm_gm"):
        log(f"{k:10s} {stats[k]}")
    log(f"WM IQR {stats['wm_iqr']}  GM IQR {stats['gm_iqr']}")

    with open(os.path.join(out, "report.json"), "w") as f:
        json.dump(stats, f, indent=2)

    make_qc(
        os.path.join(out, f"qc_{args.name}.png"),
        t1a, t2a, ratio, brain, stats,
        f"{args.name}: T1w/T2w ratio (WM median = 1) [{mask_src} mask]",
    )
    log(f"done: {out}")


if __name__ == "__main__":
    main()
