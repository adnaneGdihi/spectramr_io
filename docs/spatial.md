# Resampling, registration, skull stripping and atlases (`spectramr_io.spatial`)

Puts volumes on one grid, lays one scan over another, cuts out the brain, and carries a head scan to
a template and an atlas' labels back. For research use. Every function runs on
the device of its tensor, on the CPU and on CUDA. The searches (`register`,
`register_deformable`, `invert_displacement`, `brain_mask`) are not differentiable. `resample_to` with a `displacement`
and `jacobian` are, in the displacement; the matrix products of that gradient are exact too where a training
allows TF32 or autocasts. The masks have not been validated for clinical use.

```python
import nibabel as nib, numpy as np, torch
from spectramr_io import spatial

def load(path):
    scan = nib.load(path)
    x = torch.from_numpy(np.asarray(scan.dataobj, dtype=np.float32))
    return x, spatial.Grid.from_affine(scan.affine, x.shape)

fixed, fixed_grid = load("t1_3T.nii.gz")
moving, moving_grid = load("t2_64mT.nii.gz")

fit = spatial.register(fixed, fixed_grid, moving, moving_grid)               # rigid, any contrasts
laid = spatial.resample_to(moving, moving_grid, fixed_grid, fit.matrix)      # moving on fixed's grid
brain = spatial.brain_mask(fixed, fixed_grid)                                # boolean mask
spatial.save_transform("t2_to_t1.tfm", fit.matrix)                           # read by SimpleITK, ANTs
```

## Conventions

A volume is `(X, Y, Z)` in the order of a NIfTI array. Positions are LPS millimetres, as in SimpleITK and
ANTs; `Grid.from_affine` converts the RAS affine of a NIfTI header. A transform is a `4x4` matrix from a point of
the **fixed** (output) image to the point of the **moving** (input) image that belongs there, which is
the direction `resample_to` needs. `invert` turns it round and `compose(a, b)` applies `a` first.

## Resampling

`resample_to(image, grid, reference, transform, displacement=, interpolation=, default=)` takes leading
channel or batch axes. `interpolation` is `linear`, `nearest` (labels) or `bspline`. It agrees with
SimpleITK's `Resample` to 2e-6 of unit-variance noise. `Grid.with_spacing(1.0)` is the same field of
view at another voxel size. Nothing is smoothed first: blur an image before going to much larger
voxels (`transform:gaussian_filter`).

## Rigid and affine registration

`register(..., kind="rigid", metric="mutual_information")`; `kind` is `rigid`, `affine` or
`translation`, `metric` is `mutual_information`, `correlation` or `mean_squares`.

- Mutual information is that of Mattes et al. (IEEE TMI 2003) on 32 bins. It compares any two contrasts,
  but its highest value can lie at a small false turn: 0.2 to 0.4 mm at the edge of a simulated head
  with 3.6 mm voxels. Between images of one contrast use `correlation`, which ignores a gain and an
  offset, or `mean_squares`, which needs equal intensities.
- The similarity is taken at up to 100,000 quasi-random points, coarse to fine, climbed by BFGS.
- Without `initial` the search starts from the volume centres and from the centres of mass, each with
  rotations of 0 and 20 degrees about every axis. A head turned by more than about 40 degrees needs
  `initial`.
- Start an affine from a rigid result: `initial=fit.matrix`.
- `overlap` is the share of points that landed inside the moving volume. Below 25 % the call raises.
- On one device the result is the same from run to run. CPU and CUDA agree to a small part of a voxel,
  not bit for bit.

Look at the result. A high similarity does not prove that a registration is right.

## Deformable registration

By default `register_deformable` is symmetric-forces Demons (Thirion 1998; Vercauteren et al. 2009) after a rigid or
affine transform. It compares intensities, so both images must have one contrast; run
`match_intensities(moving, fixed)` first. It returns a displacement in mm; `jacobian` gives the local volume
change, zero or less where the field folds. The displacement is only known across edges: inside a uniform region it is what
the smoothing makes of its surroundings.

### Across contrasts and between people

`metric="local_correlation"` compares the two images in cubes of `2 radius + 1` voxels (Avants et al.,
Medical Image Analysis 2008), so the contrasts may differ and may be inverted. Each step's force is
smoothed by `smoothing_mm` (3 voxels by default), scaled to move no voxel more than a quarter voxel,
and composed with the displacement (greedy, one-sided: not the symmetric SyN of the paper). This
keeps the map from folding in practice; check `jacobian`. `fixed_mask` limits where the force acts.
`invert_displacement` gives the field of the opposite direction on the same grid, by the fixed point
of Chen et al. (Medical Physics 2008).

- The pyramid halves the voxel size per level. On a grid of 1 to 2 mm the coarsest of the three
  default levels is 4 to 8 mm. On a grid of 3 mm it is 12 mm, too coarse for the cubes: pass fewer
  levels or skip the first (`iterations=(0, 100, 50)`).
- On one device the result repeats. CPU and CUDA fields are not bit for bit equal.

SimpleITK 2.5's `SymmetricForcesDemonsRegistrationFilter` gives a wrong field when the image axes point against LPS,
as in most NIfTI files; its `FastSymmetricForcesDemonsRegistrationFilter` does not. Compare against the fast one.

## Scan to template, labels to scan

```python
result = spatial.to_template(scan, scan_grid, template, template_grid,
                             scan_mask=scan_brain, template_mask=template_brain)  # masks optional
normalised = result.to_template(scan)                  # the scan on the template's grid
labels = result.labels_to_scan(atlas_labels)           # atlas labels (template's grid) on the scan
table = spatial.region_statistics(labels, scan_grid, t1_map)  # volume_mm3, mean, median per label
```

`to_template` runs rigid, affine and local-correlation registration with the template fixed. With
`template_mask` the deformation acts, and the correlations are taken, within 5 mm of it; with
`scan_mask` too, both images are cut to their brains first. A mask outside 600 to 2200 mL draws a
warning, since the result depends on it; check each mask by eye. It reports the mean squared local
correlation after the affine and after the deformation, the Dice overlap of the masks when both are
given, and the smallest Jacobian. None of these shows that a label landed on the right structure: look at the result.

`transfer_labels` (which `labels_to_scan` calls) resamples each label's indicator linearly and takes
the largest, or takes the `nearest` voxel. `fuse_labels` merges several atlases carried to one grid
by majority, or weighted by each atlas image's local correlation with the target (a simple form of
locally weighted voting, Artaechevarria et al., IEEE TMI 2009).

**Give both masks when you can.** On one pair of real heads (two people, T1 and FLAIR) the brain
overlap was 0.96 after the affine and 0.99 after the deformation with both masks. With the template
mask alone it was 0.92 and 0.93: whole heads also differ in face, neck and field of view, which the
affine then has to fit, and the deformation did not close the difference.

**Lesions are not handled.** A tumour, resection or large infarct has no counterpart in a healthy
template and is deformed like any tissue; labels near it are not to be trusted.

## Templates and atlases you can supply

None is bundled or downloaded. Read the terms at the source before use; they were looked up in
December 2026.

| Data | Holds | Terms |
|---|---|---|
| [MNI ICBM 152 2009](https://nist.mni.mcgill.ca/icbm-152-nonlinear-atlases-2009/) | T1, T2, PD templates and brain mask | permissive McGill notice: use and redistribution without fee, keeping the copyright notice |
| [Mindboggle-101](https://mindboggle.info/data.html) | cortical and subcortical labels, templates (from OASIS and other scans) | CC BY 4.0 except where noted |
| [SRI24](https://www.nitrc.org/projects/sri24/) | multi-contrast template and labels | CC BY-SA 3.0 |
| [Harvard-Oxford](https://fsl.fmrib.ox.ac.uk/fsl/docs/license.html) (in FSL) | probabilistic cortical and subcortical atlas on MNI152 | CC BY-SA 4.0 (the rest of FSL is non-commercial) |
| [MICCAI 2012 multi-atlas](https://www.neuromorphometrics.com/2012_MICCAI_Challenge_Data.html) | OASIS scans with Neuromorphometrics labels | CC BY-NC, on request |

## Masks

`grow`, `shrink`, `open_mask` and `close_mask` take a radius in mm and respect the voxel size;
`fill_holes` and `largest_component` use face neighbours. They equal scipy's exact
distance and labelling, voxel for voxel, on both devices.

## Skull stripping

`brain_mask` is the surface method of BET (Smith, Human Brain Mapping 2002), written from the paper. It
needs no trained network.

- `threshold` (0.5) is BET's fractional intensity: smaller gives a larger mask.
- `smoothness` (2) bends the surface less than the paper's 1, whose mask changed by up to 3 % (Dice 0.97)
  when the start moved by 1e-7. At 2 the smallest Dice was 0.992, so CPU and CUDA masks are close but not equal.
- `height_mm` (150) treats what lies further below the top of the head as air. Without it the surface ran
  down the neck on a 3 T head resampled to 1.5 mm (2395 mL; 1528 mL with it, 1443 mL at 1 mm) and on a
  64 mT T1. Raise it for a very tall head, or if the lowest part of the cerebellum is cut.
- It was looked at on seven volumes of two people. Two 3 T contrasts of one person agree at Dice 0.96.
- **At 64 mT it is less reliable.** Against the 3 T mask of the same person the Dice was 0.93 (T1), 0.90 (T2)
  and only 0.77 for a T2 with 5 mm slices, where the surface leaves the skull at the top. When a 3 T scan
  exists, mask that one, register it, and carry the mask over with
  `resample_to(mask.float(), ..., interpolation="nearest") > 0.5`.
- It does not test whether the surface crosses itself, and has no correction for a brightness gradient.
