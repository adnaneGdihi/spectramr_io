# Reconstruction solvers

`spectramr_io.solvers` turns undersampled multi-coil k-space into an image with a named method. It
is gradient-free, complex64, and runs on the device of its tensors: a CPU tensor on the host, a CUDA
tensor on the GPU. A method is one Rust function over a vector space that both backends implement
(`crates/spectramr_io/src/solvers`), so the two agree to rounding.

```python
from spectramr_io import solvers

solvers.list_solvers()                     # ['zero_filled', 'cg_sense', 'l1_wavelet', 'l1_image', 'grappa', 'spirit']
solvers.solver_meta("cg_sense")            # domains, layout, requirements, parameters, citation
r = solvers.solve("l1_wavelet", kspace, mask=mask, maps=maps, lam=0.005)
r.image, r.info["iterations"], r.status()  # reading info waits for a CUDA solve
```

## What is minimised

Per item, `1/2 ||A x - y||^2 + R(x)` with `A = M F S`: coil maps `S`, the centred orthonormal DFT
`F` (`fft2c`) and the mask `M`. Sums are plain sums, and `y` where the mask is 0 is never read.

| method | `R(x)` | algorithm |
|---|---|---|
| `zero_filled` | none; returns `A^H y` | direct |
| `cg_sense` | `mu/2 ||x - x_ref||^2` | conjugate gradients |
| `l1_wavelet` | `lam ||D Psi x||_1`, `D` the detail bands of an orthonormal wavelet | FISTA |
| `l1_image` | `lam ||x||_1` | FISTA |

`lam` and `mu` are relative by default (`lambda_scale="relative"`): `lam` multiplies the item's
`max |A^H y|` and `mu` the bound `L` of `||A||^2`, so scaling the data scales the image and changes
nothing else. `lambda_scale="absolute"` uses them as written. `lam` has no default: the best value
depends on the data. With `mu=0` CG comes to fit noise, and `max_iter` is the regularisation.

`L` is `max_r ||S(r)||^2`, in closed form for one and two map sets and the trace beyond; the FISTA
step is `1 / L`. `info["lipschitz_source"]` says whether it was that bound (0), a bound
from a power iteration that fails for one start in 10^4 (1) or `lipschitz=` (2), which must not be
below the closed bound.

## Shapes

K-space is `(..., C, H, W)`. Every leading dim is a separate problem with its own step size, weight
and stopping, so a slice has the same result alone and in a batch (bit for bit on the host). The
maps `(..., C, H, W)` and the mask `(..., H, W)` have leading dims of 1 or k-space's. The mask holds
0 and 1; weights of the squared error go in `weights=`. `map_sets=True` reads maps
`(..., S, C, H, W)` and returns one image per set.

`adjoint=` takes `A^H y`, an image with mask and weights applied, in place of k-space. The iterates
are the same; without `y` there is no `data_residual` (NaN), and `objective` lacks the constant
`||y||^2 / 2`, which `info["objective_constant"]` states. A method that needs k-space refuses it.
An array of a method's own is one for the whole call, or, where `solver_meta` says `per_item`, one
per item with leading dims of 1 or k-space's.

## Stopping

An item stops when its optimality residual falls to `tol`: `||r|| / ||A^H y||` for CG, the gradient
mapping `L ||z - x|| / ||A^H y||` for FISTA. CG's own residual is a recurrence
that drifts in float32: an item that passes with it is checked once more against `A^H y - (A^H A + mu) x`,
and only then has converged. The test runs every `check_every` iterations and after
the last, on both backends, and a stopped item is held. `tol=0` runs `max_iter`. The host leaves the loop when every
item has stopped; on CUDA that needs a host read, so the loop runs on unless `early_exit=True`. The
result is the same either way.

## Checks

An item without a sample, its mask or mask times weights 0 everywhere, is refused. One whose coil
maps are 0 has the status `no_signal`. A missing requirement raises before any work, naming the method, the requirement and what was given.
A property that only makes the image worse is measured, returned in `info["quality"]` and logged:
`incoherence`, the largest side lobe over the peak of the point spread of the samples that carry
weight, over space and coupled frames together (lines weighted by their spacing), at most 0.55 for
the L1 methods; and for `cg_sense` with a line mask `g_factor_p95`, the 95th percentile over the
object of the SENSE g-factor at the mask's outer reduction, at most 4, infinite when that reduction
exceeds the coil count. Every item is measured and the worst reported. They are necessary, not
sufficient; one that says nothing about a call has the value `None`.
`strict=True` raises on an unmet one. A NaN or an infinity in an input raises.

On CUDA the call reads back the mask once and one number per input for these checks, and then
enqueues the solve on torch's current stream over one workspace from torch's allocator.

## Calibrated k-space methods

`grappa` needs no maps and a mask that is a regular lattice outside its calibration block
(`sampling` is `lattice_with_calibration`; `off_lattice`, the share of samples that break it, warns
above 0 and raises under `strict=True`). It fits one kernel per local sampling pattern of its window on the fully
sampled rectangle of the mask that holds the centre and has the most positions of the window, by
ridge regression (`lam`, relative to the Gram matrix's Frobenius norm), and fills the unsampled
points; sampled points are unchanged. A point whose window holds no sample stays zero and is counted
in `holes_without_sources`. `window_h` and `window_w` are odd; left at None an axis sampled every
`R`-th line takes `2 R + 1`, any other 5. On CUDA the Gram matrices and the solves stay on the
device; only the mask is read on the host. Patterns of fewer than 128 points are applied together.

`spirit` fits one kernel per coil over the whole window of all coils but its own centre, applies it
as a pixelwise coil matrix between two DFTs (the sum therefore wraps at the k-space edges), and
runs CG on `||(G - I) x||^2` over the unsampled values. With `dc_weight=w` the sampled values are
free too and `w ||M x - y||^2` is added. It needs at least as many calibration windows as a kernel
has unknowns. Its image-space kernels take `16 coils^2 h w items` bytes and a call above 8 GiB of
them is refused.

Both report, and with `strict=True` refuse on:

- `calibration_equations_per_unknown`, at least 2;
- `g_factor_p95`, at most 1.7: the 95th percentile over the object of the g-factor of the fitted
  interpolation weights (Breuer 2009), on a 32 x 32 grid. It is None where no lattice describes the
  mask outside its block (random 2-D masks). It is measured during the solve, so `check` shows None
  and reading it costs one host read after the solve. `spirit` reports the value of the `grappa`
  weights of the same mask.

Both refuse a line mask whose outer reduction exceeds the coil count (`reduction_over_coils`).

## Coupled axes, arrays and outputs

`solver_meta(name)` also says which leading dims a method solves together (`coupled`: echo, frame,
b-value, ...; the last leading dims of the data), which `arrays` of its own it reads
(`solve(..., arrays={"te": te})`), what it returns (`outputs`, with units, all in `r.outputs` by name) and which
regimes and task it serves (`workflows`, `task`). The six methods here couple nothing, read no
array; `grappa` and `spirit` return coil k-space (`r.outputs["kspace"]`) and the others one image, so they reconstruct the images of any regime but
spectroscopy one by one.

## Adding a method

The guide is the module page of `crates/spectramr_io/src/solvers/mod.rs`: which file each part goes
in, and the few files the lanes share.
