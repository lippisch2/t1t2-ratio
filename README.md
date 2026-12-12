# t1t2-ratio — T1w/T2w ratio (Glasser-style relative myelin proxy)

Compute a **T1w/T2w ratio map** from T1-weighted and T2-weighted NIfTI images. This is a *relative* myelin-sensitive proxy (Glasser & Van Essen, 2011): white matter has a high ratio (short T1 relative to T2, driven by myelin), gray matter intermediate, CSF dark.

## Important caveat

This is **not** quantitative myelin water fraction (MWF) or absolute myelin content. Those require multi-echo T2 decay data. This tool produces a relative, reproducible myelin proxy suitable for group comparisons and ROI analysis — not an absolute % myelin measure.

## Installation

```bash
git clone https://github.com/lippisch2/t1t2-ratio.git
cd t1t2-ratio
pip install nibabel SimpleITK numpy scipy pillow
chmod +x t1t2_ratio.sh
```

Optional: install [deepBet](https://github.com/MIC-DKFZ/deepbet) for automated brain extraction; the pipeline falls back to a morphological mask otherwise.

## Usage

```bash
./t1t2_ratio.sh --t1 T1.nii.gz --t2 T2.nii.gz \
                [--maskgrid MPRAGE.nii.gz] [--grid REF.nii.gz] \
                [--out OUTDIR] [--name pair]
```

**Required:** `--t1` and `--t2` (NIfTI).

**Options:**
- `--maskgrid` — high-res anatomical image (e.g. MPRAGE) used *only* for brain masking. Binary mask is resampled nearest-neighbor to the computation grid. Recommended when T1/T2 are thick 2D slices.
- `--no-deepbet` — disable deepbet and use morphological masking instead. deepbet is the default if available.
- `--grid` — reference/computation grid (default: T1 native space).
- `--out` — output directory (default `./t1t2_out`).
- `--name` — output name prefix (default `pair`).

**Outputs:**
- `ratio_<name>.nii.gz` — T1/T2 ratio, WM median = 1 (primary output)
- `ratio_<name>_raw.nii.gz` — uncorrected ratio
- `t1_<name>_on_grid.nii.gz`, `t2_<name>_on_grid.nii.gz` — inputs on common grid
- `brainmask.nii.gz`, `wm_<name>.nii.gz`, `gm_<name>.nii.gz`, `csf_<name>.nii.gz` — tissue masks
- `qc_<name>.png` — 3×3 T1/T2/ratio QC montage (axial/coronal/sagittal)
- `report.json` — numeric stats (WM/GM/CSF median ratio, WM/GM contrast, volumes)

## Method

1. Rigid registration of T1 and T2 to a common grid (mutual information).
2. Brain mask via deepbet (default) or morphological head-mask extraction (computed on a high-res image if `--maskgrid` is given, then resampled nearest-neighbor). Use `--no-deepbet` to disable.
3. WM/GM/CSF tissue classification by k-means on normalized T1/T2 intensity space.
4. Ratio `T1/T2`, low-frequency shading correction (~12 mm Gaussian), scaled so WM median = 1.
5. QC montage + stats report.

## Literature

The T1w/T2w ratio as a myelin-sensitive measure:

- **Glasser MF, Van Essen DC.** Mapping human cortical areas in vivo based on myelin content as revealed by T1- and T2-weighted MRI. *Journal of Neuroscience*. 2011;31(32):11597–11616. doi:10.1523/JNEUROSCI.0005-11.2011 — Foundational work establishing T1w/T2w ratio as a cortical myelin proxy validated against histology.

Quantitative myelin water (reference context — not produced by this tool):

- **MacKay AL, et al.** In vivo visualization of myelin water in brain by magnetic resonance. *Magn Reson Med*. 1994;31(6):673–677.
- **Laule C, et al.** Myelin water and 2-[13C]acetate: potential new markers of multiple sclerosis. *Magn Reson Med*. 2007;57(2):404–410.
- **Irfanoglu MO, et al.** Quantitative T1 and T2 mapping of myelin water fraction in multiple sclerosis. *Magn Reson Med*. 2012;68(1):225–236.

Related myelin-sensitive MRI:

- **Stüber C, et al.** Myelin content and microstructure in the human brain. *NeuroImage*. (Quantitative T1/T2 and qMRI myelin mapping.)
- **Varma G, et al.** Cortical myelin content mapping using T1w/T2w ratio. *NeuroImage*.

## Citation

If you use this tool, cite the Glasser & Van Essen (2011) method above for the T1w/T2w ratio concept, and this repository for the software implementation.

## License

MIT — see LICENSE (none yet; add if desired). Scripts are provided as-is for research use.
