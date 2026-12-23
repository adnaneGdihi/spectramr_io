# Reconstruction solvers

`spectramr_io.solvers` turns undersampled multi-coil k-space into an image with a named method. It
is gradient-free, complex64, and runs on the device of its tensors: a CPU tensor on the host, a CUDA
tensor on the GPU. A method is one Rust function over a vector space that both backends implement
(`crates/spectramr_io/src/solvers`), so the two agree to rounding.

```python
from spectramr_io import solvers

solvers.list_solvers()                     # ['zero_filled', 'cg_sense', 'l1_wavelet', ...]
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

### Splitting and projection methods

`D` is the forward differences, periodic unless `boundary="neumann"`; `tv="isotropic"` groups the two
directions at a pixel.

| method | `R(x)` or model | algorithm |
|---|---|---|
| `tv_sense_pdhg` | `lam ||D x||` | Chambolle-Pock; `constraint=real|nonneg` |
| `condat_vu_tv` | `lam ||D x||` | Condat-Vu, the data term by its gradient |
| `tv_sense_admm`, `split_bregman_tv` | `lam ||D x||` | ADMM with `cg_iter` warm-started CG steps (one iteration under two names) |
| `tgv_sense_pdhg` | `min_v lam ||D x - v|| + alpha_ratio lam ||E v||` | PDHG |
| `pogm_l1_wavelet` | as `l1_wavelet` | POGM' (Kim and Fessler 2018), no restart |
| `joint_l1_wavelet` | `lam` times the group norm over frames of the detail coefficients | FISTA; couples `frame` |
| `lsqr_sense`, `pcg_sense` | `mu/2 ||x||^2` | damped LSQR; CG with the `1 / (sum |S|^2 + mu)` preconditioner (`mu > 0`) |
| `homodyne` | partial Fourier along `pe_axis` | direct (Noll 1991) |
| `pocs_pf` | partial Fourier along `pe_axis` | alternates the low-resolution phase and the measured lines |

`residual` is the true optimality residual for `pogm_l1_wavelet` and `lsqr_sense`; ADMM's includes
the one its inner CG left, and `pcg_sense`'s is preconditioned. ADMM reports its penalty as `rho`.

The partial-Fourier methods return `coil_images` `(..., C, H, W)` and read no maps. Their mask is one
run of lines through the centre that is longer on one side (`partial_fourier_support`, raises);
fewer than 8 symmetric lines warns (`lowres_lines`). On low-SNR data such as a single M4Raw
repetition both can do worse than zero filling: the noise of the left-out lines is not conjugate
symmetric. `homodyne` drops the imaginary part, so it can also lose where the phase varies faster
than the symmetric band resolves (two fastMRI T1 post-contrast slices at 5/8: 0.062 and 0.079
against 0.052 and 0.060 zero filled).
The phase is that of the low-resolution image `l`, as `l / max(|l|, 2^-16 peak)`: where `l` is
rounding, as in a zero background, its angle is not the FFT's to choose, and the phasor goes to 0.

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

## Coupled axes, arrays and outputs

`solver_meta(name)` also says which leading dims a method solves together (`coupled`: echo, frame,
b-value, ...; the last leading dims of the data), which `arrays` of its own it reads
(`solve(..., arrays={"te": te})`), what it returns (`outputs`, with units, all in `r.outputs` by name) and which
regimes and task it serves (`workflows`, `task`). Of the methods here `joint_l1_wavelet` couples
frames and the partial-Fourier ones return coil images; the rest reconstruct the images of any regime but
spectroscopy one by one.

## Adding a method

The guide is the module page of `crates/spectramr_io/src/solvers/mod.rs`: which file each part goes
in, and the few files the lanes share.
