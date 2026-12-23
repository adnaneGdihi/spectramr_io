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

## Low-rank and multi-frame methods

These take the last leading dim of k-space as frames (echoes, repetitions, time points; 2 to 32,
`subspace_cg` 2 to 4096) and solve them together. `C(x)` is the matrix of pixels by frames.

| method | objective or constraint | algorithm |
|---|---|---|
| `nuclear` | `lam ||C(x)||_*` | FISTA, thresholding of the singular values |
| `llr` | `lam` times the nuclear norm of `C` of every `block x block` tile | FISTA |
| `temporal_fft` | `lam ||F x||_1`, `F` the orthonormal DFT along the frames | FISTA |
| `l_plus_s` | `x = L + S`, `lam_low_rank ||C(L)||_* + lam_sparse ||F S||_1` | FISTA |
| `subspace_cg` | `x = Phi c`, `Phi = arrays["basis"]` `(E, K)`; `mu/2 ||c||^2` | conjugate gradients |

`llr` moves its tiles by a random shift in every iteration (`seed=` is then required, and the shift
is the same for every item); `shift="fixed"` tiles from the origin, as `bart pics -R L -n` does.
BART multiplies its weight by `sqrt(P) + sqrt(E) + sqrt(log(B min(P, E)))` (`P` pixels of a block,
`B` blocks); `lam` here is used as written. For coil-array k-space low-rank over coils (CLEAR), pass
`kspace.unsqueeze(1)` to `llr`: the coils are then the frames. `l_plus_s` returns `image`,
`low_rank` and `sparse`; `subspace_cg` returns `image` and `coefficients`.
The basis needs orthonormal columns (`||Phi^H Phi - I|| <= 1e-4`, else it raises). The nuclear norm
of a whole series wants weights far above an L1 weight (try 0.1 to 1). With random shifts `llr`'s
objective changes every iteration, so `tol` only means something with `shift="fixed"`. An item with
`A^H y = 0` has the status `no_signal`. `info["lambda_sparse"]` is `l_plus_s`'s second weight.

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
regimes and task it serves (`workflows`, `task`). The methods of the first table couple nothing, read no
array and return one image, so they reconstruct the images of any regime but
spectroscopy one by one.

## Voxelwise fits and dictionary matching

These take an image series `(..., E, H, W)` complex64 (coil images `(..., E, C, H, W)` for the two
phase methods), no mask and no maps, and fit every pixel along the coupled axis `E` on its own. Echo
times and the like are `arrays`. A pixel that fails (no signal, a singular system, a parameter at the
bound of its search) is NaN in every map and 0 in `valid`; it is never given a default value.

| method | model | arrays | outputs | proof |
|---|---|---|---|---|
| `linfit` | `design c = y`, `P <= 8` | `design (E, P)` | `coefficients`, `residual`, `valid` | NumPy `lstsq` |
| `t2_loglin` | `\|S\| = s0 exp(-TE/T2)`, weights `\|S\|^2` | `te` ms | `t2` ms, `r2` 1/ms, `s0` | NumPy weighted fit, qMRI scan |
| `r2star_varpro` | `\|S\| = s0 exp(-TE R2*) [+ floor]`, `E <= 64` | `te` ms | `r2star`, `t2star`, `s0`, `floor` | SciPy, qMRI scan |
| `adc_loglin` | `\|S\| = s0 exp(-b ADC)` | `b_values` s/mm^2 | `adc` mm^2/s, `s0`, `log_s0` | gan_mri `fit_adc_loglinear`; planted decay on an M4Raw image |
| `t1_ir` | `S = a + b exp(-TI/T1)`, `E <= 64`; `data="complex"` or `"magnitude"` | `ti` ms | `t1` ms, `a`, `b`, `inversion_efficiency` | SciPy, inversion-recovery scan |
| `pc_velocity` | `v = venc/pi angle(sum_c x conj x_ref)` | `venc`, one per direction | `velocity`, `magnitude`, `speed` | gan_mri `referenced_decode_images`; planted phase |
| `b0_two_echo` | `s = rho exp(+i 2 pi f TE)` | `te` ms, two | `b0` Hz, `alias_limit` | planted field on M4Raw coil images |
| `mrf_match` | largest `\|<d, x>\| / \|\|d\|\|` | `dictionary (N, T)`, `table (N, P)` | `parameters`, `m0`, `match` | NumPy on the 100 mT dictionary |
| `mrf_match_svd` | the same in the leading subspace; `rank=` or `energy=` | as above | and `energy_kept` | NumPy SVD |

`t1_ir`, `r2star_varpro`: the time constant is searched on a log grid (`grid`, default 256) and
refined by golden sections. `valid` says the model is there, not that the estimate is precise. It
needs: a last bracket off both bounds; a residual `r` below that of either bound by more than
rounding; and the model beating one constant, `(r / r0)^(dof/2) <= significance` with `r0` the
constant's residual, `dof` the reals fitted minus the parameters, default 0.005 (1 disables it).
This is the F test with two numerator degrees of freedom (time constant and amplitude) applied
after the search, so it screens out flat voxels and is not an exact level. No standard error is
returned yet: a short echo train at low SNR gives a valid but noisy time constant. For T1 2500 ms
at TI 50..3000 ms and 3 % noise the Cramer-Rao bound on one voxel is 17 %, and the median of the
magnitude fit sits 3.7 % high, as SciPy's polarity search on the same data does.

`t2_loglin` gives an echo at or below its floor `eps` no weight and refuses a decay under 1e-6 in
`ln`; `adc_loglin` (`weighting="signal"` weighs by `|S|^2`) keeps gan_mri's floor and clears `valid` where it applied. An all-zero item has
status `no_signal`.

`mrf_match*` score `chunk` atoms at a time against 4096 voxels, so the device workspace grows with
the data, not the dictionary. `match` divides by the voxel's whole norm, so what compression loses
shows. An atom with under 1e-6 of its energy in the subspace never matches. Short fingerprints
compress poorly: check the parameter maps, not `energy_kept`, before using `mrf_match_svd`. The sign
of a field map is plus: phase grows as `+2 pi f t`.

## Reconstruction with the dictionary (MRF)

| method | takes | returns | proof |
|---|---|---|---|
| `blip` | k-space `(..., T, C, H, W)`, `mask`, `maps`, `dictionary (N, T)`, `table (N, P)`; `3 <= T <= 4096` | `image` (the series), `parameters`, `m0`, `match`, `valid` | float64 NumPy iteration, planted parameters, 0.1 T MRF images |

`blip` (Davies et al. 2014) is `x <- P(x + mu A^H (y - A x))`, `P` the match of `mrf_match` with
`x_v <- m0 d_k`. Every step tries `mu` = the data elements per measured element over `L` and halves
it, per item, while `mu ||A dx||^2 > ||dx||^2`; a rejected trial counts as an iteration, and at
`1 / L` every step is accepted, so `||A x - y||` does not increase. A step size that only shrinks
stopped in a wrong fixed point at half sampling (69 of 248 voxels on noiseless planted data). The
problem is not convex: `converged` says `x` is a fixed point to `tol`, not that it is the best one.

A voxel is `valid` when both hold, with `z = x + A^H (y - A x) / L` and `N` atoms: its energy
`sum_t ||S||^2 |x_t|^2` is above `margin ln(N / alpha) 2 J / (n f)`, `2 J / n` the mean squared
residual per measured element and `f` the measured share; and `|<x, z>| / (||x|| ||z||)` is above
`sqrt(1 - (alpha / N)^(1 / (T - 1)))`, what a voxel of white noise passes with chance `alpha`
(`significance`, default 0.005). `margin` (default 2) is empirical, without a derivation: with it no
voxel of the noise-only problems of the tests passes. `match` is returned for every voxel, so a
caller can apply a threshold of its own; the other maps are NaN where `valid` is 0.

The rule is conservative: at a noise level of 0.3 (unit maps and amplitude about 2) only 1 to 34 %
of the object's voxels are valid, while up to 5 % of an empty background passes through aliasing
(both measured on a NumPy prototype of the rule).

Known limits: no `x_init`, no replaceable `adjoint`, no temporal-subspace compression. The
conjugated atoms are held for the whole solve, `8 N T + 4 N` bytes beside the dictionary.

A long fingerprint can also be reconstructed in a temporal subspace first: `subspace_cg` with the
leading left singular vectors of `dictionary^T` as `basis` (it couples up to 4096 frames), then
`mrf_match` on its `image`.

## Transmit field (B1)

| method | takes | returns | proof |
|---|---|---|---|
| `b1_dam` | images `(..., 2, H, W)` at `a` and `2a`, `flip_angle`, `noise_sigma` | `b1`, `flip_angle` (deg), `valid` | closed form, planted fields, qMRLab demo |
| `b1_afi` | images `(..., 2, H, W)` of `TR1`, `TR2`, `flip_angle`, `tr1`, `tr2`, `noise_sigma` | `b1`, `flip_angle` (deg), `valid` | closed form, two-TR steady state, qMRLab demo |

`b1_dam` is `alpha = arccos(s2 / (2 s1))` and needs `TR >> T1`, so `a <= 90` degrees. `b1_afi` is
`alpha = arccos((r n - 1) / (n - r))`, `r = s2 / s1`, `n = TR2 / TR1`, and needs `TR << T1`. Both
use magnitudes. A voxel is `valid` when the arc cosine's argument is in range and
`s1^2 > 2 ln(1 / significance) noise_sigma^2`: a magnitude of pure complex Gaussian noise passes
that with chance `significance`. `noise_sigma` is the standard deviation of one real channel;
root-sum-of-squares images have a heavier noise tail, so more of their noise passes. Near
`alpha = 0` the arc cosine is ill-conditioned and noise pushes voxels out of range.

## MP2RAGE T1

`t1_mp2rage` takes the complex, coil-combined images of the two inversion times `(..., 2, H, W)`,
the sequence (`ti1`, `ti2`, `tr`, `tr_flash`, `flip1`, `flip2`, `shots_pre`, `shots_post`,
`efficiency` 0.96) and `noise_sigma`, and returns `t1` (ms), `uni` and `valid`. `uni` is
`Re(conj(s1) s2) / (|s1|^2 + |s2|^2)`; `t1` is read from the steady state's `uni(T1)` over
`[t1_min, t1_max]` (50 to 5000 ms), from its largest value down to the smallest after it. A voxel is
`valid` when `uni` lies strictly inside that branch and `|s1|^2 + |s2|^2 > 2 k noise_sigma^2`,
`exp(-k) (1 + k) = significance`. Magnitude images lose the sign of `uni` and give wrong T1. No B1
correction; `T2*` during the readout is not modelled. Proof: a Bloch iteration of the sequence,
planted T1 and the qMRLab demo.

## Adding a method

The guide is the module page of `crates/spectramr_io/src/solvers/mod.rs`: which file each part goes
in, and the few files the lanes share.
