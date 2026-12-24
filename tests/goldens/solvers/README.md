# Solver goldens

Reference outputs for `spectramr_io.solvers`, produced by third-party code (sigpy, pywt, SciPy,
NumPy, BART v1.0.00) and never by our solvers. `make_goldens.py` rebuilds every `.npz` and `.json`
file but `nonlinear.npz`; the two BART files are rebuilt only when `$BART_TOOLBOX_PATH/bart` exists.

GRAPPA has no stored reference output: `grappa_check.py` implements its definition with NumPy
`lstsq`, and the fixture holds only inputs (`kspace` with `mask_grappa_r2`, and the synthetic
`grappa_synthetic_kspace`) and the measured zero-filled error.

## Data: M4Raw, CC BY 4.0

Lyu et al., "M4Raw: A multi-contrast, multi-repetition, multi-channel MRI k-space dataset for
low-field MRI research", Scientific Data 2023. Zenodo record 10.5281/zenodo.8056074, licence
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

Source files: `multicoil_train/2022061001_T101.h5` (also `T102`, `T103` for the `stack_*` arrays),
slice 8 (0-based), 4 coils, 256 x 256.

Changes made to the data: one slice selected; k-space cropped to the central 96 x 128 (`kspace`) and
48 x 64 (`stack_kspace`), which lowers the resolution and keeps the full field of view; `fov_kspace`
is the centred DFT of a 32 x 48 image-space crop, with the same crop of the file's
`reconstruction_rss`; coil maps computed with `sigpy.mri.app.EspiritCalib` (calib 24, kernel 6,
thresh 0.02, crop 0.95); retrospective undersampling masks; `nufft_samples` is an exact non-uniform
DFT of a 16 x 24 image crop through two maps. `grappa_synthetic_kspace` is synthetic and holds no M4Raw data. No
fastMRI data is used.

## Files

| file | content |
|---|---|
| `inputs.npz` | k-space `(C, H, W)` complex64, maps, masks `(H, W)` float32 (0/1), trajectory, basis |
| `outputs.npz` | one reference array per golden, complex64 or float32 |
| `manifest.json` | per golden: reference, tolerance, parameters, objective, second-route checks |
| `bart_outputs.npz` | TGV (sigpy), all-coefficient Haar L1 (sigpy) and NLINV (BART) arrays |
| `bart.json` | BART version and, per method, its agreement with the sigpy side |
| `nonlinear.npz` | BART `nlinv -m 2` (second set empty here) and sigpy `JsenseRecon` images for plausibility checks, by `make_nonlinear.py` |
| `grappa_check.py` | NumPy GRAPPA from its definition, imported by the GRAPPA tests |
