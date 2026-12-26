# Resampling, registration and skull stripping (`spectramr_io.spatial`)

Puts volumes on one grid, lays one scan over another, and cuts out the brain. Every function runs on
the device of its tensor, on the CPU and on CUDA. None is differentiable. The masks have not been
validated for clinical use.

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

`register(..., kind="rigid" | "affine" | "translation", metric="mutual_information" | "mean_squares")`.

- The similarity is Mattes' mutual information (Mattes et al., IEEE TMI 2003) on 32 bins, at up to
  100,000 quasi-random points, coarse to fine, climbed by BFGS.
- Without `initial` the search starts from the volume centres and from the centres of mass, each with
  rotations of 0 and 20 degrees about every axis. A head turned by more than about 40 degrees needs
  `initial`.
- Start an affine from a rigid result: `initial=fit.matrix`.
- `overlap` is the share of points that landed inside the moving volume. Below 25 % the call raises.
- On one device the result is the same from run to run. CPU and CUDA agree to a small part of a voxel,
  not bit for bit.

Look at the result. A high similarity does not prove that a registration is right.

## Deformable registration

`register_deformable` is symmetric-forces Demons (Thirion 1998; Vercauteren et al. 2009) after a rigid or
affine transform. It compares intensities, so both images must have one contrast; run
`match_intensities(moving, fixed)` first. It returns a displacement in mm; `jacobian` gives the local volume
change, zero or less where the field folds. The displacement is only known across edges: inside a uniform region it is what
the smoothing makes of its surroundings.

SimpleITK 2.5's `SymmetricForcesDemonsRegistrationFilter` gives a wrong field when the image axes point against LPS,
as in most NIfTI files; its `FastSymmetricForcesDemonsRegistrationFilter` does not. Compare against the fast one.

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
