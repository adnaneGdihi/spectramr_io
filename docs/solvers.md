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
| `irls` | `lam / (2 - 2p) sum |x|^(2 - 2p)` | reweighted least squares |
| `nlcg` | `lam sum sqrt(|D Psi x|^2 + eps)` | nonlinear conjugate gradients |
| `iht` | `lam^2 / (2 L) ||D Psi x||_0` | gradient steps with a hard threshold |
| `constrained_sense` | none; `x` in a set | accelerated projected gradients |

`lam` and `mu` are relative by default (`lambda_scale="relative"`): `lam` multiplies the item's
`max |A^H y|` and `mu` the bound `L` of `||A||^2`, so scaling the data scales the image and changes
nothing else. `lambda_scale="absolute"` uses them as written. `lam` has no default: the best value
depends on the data. With `mu=0` CG comes to fit noise, and `max_iter` is the regularisation.

`L` is `max_r ||S(r)||^2`, in closed form for one and two map sets and the trace beyond; the FISTA
step is `1 / L`. `info["lipschitz_source"]` says whether it was that bound (0), a bound
from a power iteration that fails for one start in 10^4 (1) or `lipschitz=` (2), which must not be
below the closed bound.

### Options that are methods of their own elsewhere

- ISTA is `l1_image` or `l1_wavelet` with `momentum="none"`, and Landweber's iteration that with
  `lam=0` too.
- `mu=` on `l1_image` and `l1_wavelet` adds `mu/2 ||x||^2` (elastic net), relative to `L`.
- `shift="random"` with `seed=` on `l1_wavelet` moves the image by one new shift in every iteration
  (cycle spinning), which reduces blocking. It averages nothing and minimises nothing: the iterate
  keeps moving, all `max_iter` iterations run and no item ends as `converged`. The convergence class
  in `list_solvers` is that of `shift="fixed"` and claims nothing here. `info["objective"]` is that
  of `shift="fixed"` at the result. Momentum is off by default then (`momentum="auto"`): on two
  synthetic problems with two wavelets and eight seeds the error was lower without it in 93 of 96
  runs of 100 to 300 iterations; of the runs of 60 it was lower in all 16 with Haar and in none with
  db4.

### Constraints, a count and a smoothed norm

`constrained_sense` restricts a pixel to the real numbers (`values="real"`, the default), to those
not negative (`"nonneg"`) or to a known phase (`"phase"`, from `arrays["phase"]`; a pixel is then a
real multiple of it, also a negative one, and where the array is 0 the phase is 0), and takes
`arrays["support"]`, whose values must be 0 or 1, and `upper=` (the largest `|x|`, in the units of the image) with any of them.
The first three need maps that carry the receive phase.

`iht` keeps the wavelet details above `lam / L` and removes the others, without shrinking what it
keeps. It has no guarantee: the result depends on the start, and `x_init=` from `l1_wavelet` is a
good one. A detail at the threshold is kept or removed by its last bit, so the CPU and CUDA agree
to rounding only on data where none comes near it.

`nlcg` is the method of Lustig et al. (2007) with a closed-form step (Labat and Idier 2008) in place
of a line search. `smoothing` sets `sqrt(eps)` relative to `max |A^H y| / L`. It solves nearly the
problem of `l1_wavelet` at the same cost per iteration; prefer `l1_wavelet` unless the smoothed norm
is wanted.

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
`tgv_sense_pdhg`'s `objective` takes the penalties at the solve's own `v`, so it is an upper bound on
the minimum over `v` until convergence.

The partial-Fourier methods return `coil_images` `(..., C, H, W)` and read no maps. Their mask is one
run of lines through the centre that is longer on one side (`partial_fourier_support`, raises);
fewer than 8 symmetric lines warns (`lowres_lines`). `ComplementaryRepMasking` draws such a mask
with the `partial_fourier` pattern; its lines are columns, so `pe_axis="w"`. The run must be longer
than half of the whole axis, zero-padded lines included: 5/8 of M4Raw's 195 acquired lines of 256
(122) is refused, 6/8 (146) is taken. On low-SNR data such as a single M4Raw
repetition both can do worse than zero filling: the noise of the left-out lines is not conjugate
symmetric. `homodyne` drops the imaginary part, so it can also lose where the phase varies faster
than the symmetric band resolves (two fastMRI T1 post-contrast slices at 5/8: 0.062 and 0.079
against 0.052 and 0.060 zero filled).

The phase is that of the low-resolution image `l`, as `l / max(|l|, 2^-14 peak)`, with the peak of
that coil's own image: where `l` is rounding, as in a zero background, its angle would be the FFT's
noise. Pixels whose low-resolution image is below 2^-14 of their coil's peak therefore lose signal
(the phasor goes to 0 with `l`) instead of getting a random phase.

### Krylov, block and stochastic methods

| method | `R(x)` or system | algorithm | checked against, float64 |
|---|---|---|---|
| `lsmr_sense` | `mu/2 ||x - x_ref||^2` | LSMR (Fong and Saunders 2011) | SciPy `lsmr`, iterates 1, 4 and 9 |
| `minres_sense` | `mu/2 ||x - x_ref||^2` | MINRES (Paige and Saunders 1975) | SciPy `minres`, iterates 1, 4 and 9 |
| `chebyshev_sense` | `mu/2 ||x - x_ref||^2`, `mu > 0` | Chebyshev semi-iteration | NumPy, Saad's algorithm 12.1 |
| `kaczmarz_sense` | `mu/2 ||x - x_ref||^2` | block Kaczmarz (ART), blocks of coils | NumPy sweeps, direct solve |
| `gmres_spirit`, `bicgstab_spirit` | `P (I - G) x = 0`, samples held | GMRES(`restart`), BiCGSTAB | SciPy iterates, NumPy kernels |
| `gmres_sense_b0`, `bicgstab_sense_b0` | `(A_0^H W A + mu) x = A_0^H W y` | GMRES(`restart`), BiCGSTAB | dense solve, SciPy iterates |
| `spdhg_tv_sense` | `lam ||D x||` | stochastic primal-dual (Chambolle et al. 2018) | NumPy ADMM minimum; `order="all"` step by step |
| `os_l1_wavelet` | as `l1_wavelet` | SAGA, or ordered subsets with `correction="none"` | NumPy FISTA minimum; the subsets step by step |
| `lbfgs` | as `nlcg` | L-BFGS (Liu and Nocedal 1989) | SciPy `L-BFGS-B` minimum; NumPy iterates |
| `prox_newton_l1_wavelet_tv` | `lam ||D Psi x||_1 + lam_tv sum sqrt(|D x|^2 + eps)` | proximal Newton (Lee et al. 2014) | NumPy FISTA minimum |
| `vdamp` | none; one coil | VDAMP (Millard et al. 2020), algorithm 2 | NumPy iterates |

**One problem, five algorithms.** `cg_sense`, `lsmr_sense`, `minres_sense`, `chebyshev_sense` and
`kaczmarz_sense` have one solution; prefer `cg_sense`. LSMR and MINRES lower `||A^H r||` in every
iteration, so stopping early never leaves a worse residual than a step before. The Chebyshev steps
depend on the bounds alone, not on the data: the result after a fixed count is one linear function
of the data and needs no inner product. Its interval is `[mu, L + mu]`; if `L` is below the largest
eigenvalue it diverges, so `bound="power"` takes the seeded power iteration's estimate, which is
raised to hold but for one start in 10^4. A Kaczmarz sweep visits the blocks in order and costs one
CG iteration; it needs many more of them for a small `mu`.

**Systems that are not Hermitian.** CG does not apply to them, and this is the only reason to use
GMRES or BiCGSTAB here. The SPIRiT rows ask the kernels to predict exactly the values that are
missing, as many equations as unknowns: the limit of `spirit_pocs` where that converges. `spirit`
solves a least squares problem over all points instead. On an M4Raw slice with every second line their
errors were 0.119 and 0.122 (0.183 zero filled). The
off-resonance rows leave the field out of the adjoint, which halves the cost of an iteration. On
exact data they have the solution of `cg_sense_b0`, on noisy data another one, and prefer
`cg_sense_b0`. This formulation is ours, not a paper's. It holds while the field turns the phase by a
fraction of a cycle over the readout: at 60 Hz over 10 ms (0.6 cycles) eigenvalues have a negative
real part and BiCGSTAB stalls, as SciPy's does in float64. BiCGSTAB is also sensitive
to rounding before it converges: at the default `mu` a change of 6e-8 in the data moved its iterate 20
by 1.2e-3 of the peak on a 64 x 48 problem (1.9e-5 at `mu=0.1`), GMRES by 2e-6 at its end. SciPy's BiCGSTAB in complex64 loses as much. Prefer
`gmres_sense_b0` where memory allows it. GMRES keeps `restart + 1` images.

**Blocks and draws.** `blocks` cuts the coils into runs (default: one per coil). The random order of
`spdhg_tv_sense` and `os_l1_wavelet` derives from the required `seed`, is the same on the CPU and on
CUDA, and is shared by the items of a batch. An iteration is one expected pass over the coils. Both were
slower than `tv_sense_pdhg` and `l1_wavelet` on 4 coils, 3 to 5 times per pass on the CPU and on a
P100; a gain with more coils has not been measured.
`os_l1_wavelet` with `correction="none"` stalls near the minimum (5e-3 away in the test, where SAGA
ends 3e-5 away) and does not reach a small `tol`.

**Second-order methods.** `lbfgs` takes the closed-form step of `nlcg`, not a line search, and keeps
`2 memory` more images. It needs about as many iterations as `nlcg` (63 against 68 at
`smoothing=1e-3` on a 16 x 16 problem, no fewer on an M4Raw slice) and twice the time for each, so
prefer `nlcg`. `prox_newton_l1_wavelet_tv` takes `inner` applications of `A^H A` for each
direction and needs `smoothing > 0`; `objective` contains the smoothed total variation.

**`vdamp`** needs `arrays={"probability": p}`, the chance with which the mask took each point, and
`noise_std` in the units of the data. It sets its own thresholds. The theory asks for one coil and
points drawn independently from `p`: several coils are refused, but a line mask cannot be told
apart from a point mask with a wrong `p`, and gives a wrong image. The thresholds are the best of 64
values up to one `sqrt(tau)` above the largest expected noise; the paper tries the magnitudes of the
coefficients. It minimises nothing, so there is no objective, and `residual` is the change between
iterations. On small planes and at high acceleration it can leave its solution (a noise-free 16 x 32
phantom went from an error of 0.16 after 4 iterations to 0.43 after 20): an item whose change exceeds
the size of the first estimate ends as `diverged` and gets the estimate of the smallest change. A
slower rise stays unnoticed, so look at `residual`; above 0.3 the image was usually worse than an
earlier one. From the third iteration on, 64 x 64 and 128 x 128 phantoms stayed below 0.1.

**Douglas-Rachford and SDMM** are options of `tv_sense_admm`. ADMM with `relaxation=alpha` is the
Douglas-Rachford iteration with that relaxation on the dual problem, held to a NumPy version of the
latter at 0.7, 1 and 1.6. `data_rho=` splits the data term as well, which is SDMM: other
iterates (held to NumPy's at 0.5, 1 and 3), the same minimum. `residual` is that of the optimality
conditions for every `relaxation`, checked in float64 at 0.3, 1 and 1.7.

## Low-rank and multi-frame methods

These take the last leading dim of k-space as frames (echoes, repetitions, time points; 2 to 32,
`subspace_cg` 2 to 4096) and solve them together. `C(x)` is the matrix of pixels by frames.

| method | objective or constraint | algorithm |
|---|---|---|
| `nuclear` | `lam ||C(x)||_*` | FISTA, thresholding of the singular values |
| `llr` | `lam` times the nuclear norm of `C` of every `block x block` tile | FISTA |
| `temporal_fft` | `lam ||F x||_1`, `F` the orthonormal DFT along the frames | FISTA |
| `kt_focuss` | `lam / (2 - 2p) sum |F (x - x_ref)|^(2 - 2p)` | reweighted least squares |
| `kt_blast` | `mu/2 ||F (x - x_ref) / s||^2`, `s = |F (training - x_ref)|` | conjugate gradients |
| `kt_pca` | `mu/2 ||F (x - x_ref) / s||^2`, `F` the principal components of `training - x_ref`, `s` as above | conjugate gradients |
| `kt_slr` | `lam_low_rank ||C(x)||_* + lam_sparse sum sqrt(|D_h x|^2 + |D_w x|^2 + temporal_weight |D_t x|^2)` | Condat-Vu |
| `complex_difference` | `lam sum |x_(v+1) - x_v|` over velocity encodings | Condat-Vu |
| `l_plus_s` | `x = L + S`, `lam_low_rank ||C(L)||_* + lam_sparse ||F S||_1` | FISTA |
| `storm`, `storm_nufft` | `lam/2 sum_ij L_ij <x_i, x_j>`, `L = arrays["laplacian"]` `(E, E)` | conjugate gradients |
| `subspace_cg` | `x = Phi c`, `Phi = arrays["basis"]` `(E, K)`; `mu/2 ||c||^2` | conjugate gradients |

`kt_slr` is k-t SLR with `p = 1`, the convex case; the paper's `p < 1` is not offered.
`complex_difference` treats static tissue, which cancels between encodings, as the sparse part: for
two encodings its penalty is the L1 norm of the complex difference image, for more it is on
consecutive ones. `pc_velocity` reads the velocities from its images. The image that all encodings
share has no penalty (Kwak et al. 2013 add a sparsity term for each image; this method does not), so
only the coils and the lines of all encodings together determine it. Sample different lines in each:
when all share theirs, the method regularises the shared image no more than `cg_sense` with `mu=0`
does. On one small problem with the same five centre lines in both encodings the minimiser was noise
37 times the size of the image.

`storm` (SToRM) ties each frame to the frames like it, which suits motion that comes back.
`solvers.graph_laplacian(navigators)` makes `L` from one signal per frame that every frame samples,
such as the centre of k-space; `lam` is relative to the bound of `||A||^2`, and `laplacian` must be
Hermitian and positive semi-definite, each checked to 1e-5 of its largest element. For the
unnormalised `L = D - W` that it makes, the penalty is `lam/4 sum_ij W_ij ||x_i - x_j||^2`.

`llr` moves its tiles by a random shift in every iteration (`seed=` is then required, and the shift
is the same for every item); `shift="fixed"` tiles from the origin, as `bart pics -R L -n` does.
BART multiplies its weight by `sqrt(P) + sqrt(E) + sqrt(log(B min(P, E)))` (`P` pixels of a block,
`B` blocks); `lam` here is used as written. For coil-array k-space low-rank over coils (CLEAR), pass
`kspace.unsqueeze(1)` to `llr`: the coils are then the frames. `l_plus_s` returns `image`,
`low_rank` and `sparse`; `subspace_cg` returns `image` and `coefficients`.
The basis needs orthonormal columns (`||Phi^H Phi - I|| <= 1e-4`, else it raises). The nuclear norm
of a whole series wants weights far above an L1 weight (try 0.1 to 1). With random shifts `llr`'s
objective changes every iteration, so `tol` only means something with `shift="fixed"`. An item with
`A^H y = 0` has the status `no_signal`. `info["lambda_sparse"]` is the second weight of
`l_plus_s` and `kt_slr`, `info["lambda_motion"]` that of `xd_grasp`.

## Structured low rank

`sake` completes the k-space of all coils without maps or calibration lines: it truncates the
block-Hankel matrix (windows by `coils * kernel^2`) to its leading singular vectors, averages back
and puts the measured samples back, `max_iter` times. It takes `(..., C, H, W)` and returns
`kspace`. Give `rank` or `threshold` (a fraction of the largest singular value); neither has a
default. A rank just above the number of singular values that stand clear of the noise is the usual
choice: look at the spectrum of the calibration region, and compare `info["data_residual"]` and
`info["tail_energy"]` across ranks. The problem is not convex, so the status is `max_iter`, never
`converged`.

There is no size limit. The block-Hankel matrix is complex128, windows by `coils * kernel^2`, one
for all items, which are lifted in turn: 32 coils at 320 x 320 with the default 6 x 6 window make
99225 x 1152, 1.7 GiB, and the product with the `k` kept or subspace columns adds `99225 k * 16`
bytes. On CUDA all of it is one workspace from torch's allocator, so a call that does not fit raises
`torch.cuda.OutOfMemoryError` with the size before anything runs.

The rank matters a lot: on a synthetic 8-coil disc at R = 2 the error is 0.10 at rank 30 and 0.21 at
rank 50 (0.23 zero filled), so do not take a rank from another data set. With 4 coils and no
calibration lines `sake` is of little use: M4Raw at R = 2 gives an RSS error of 0.471 against 0.494
zero filled.

With `rank` and `eigen="auto"` the vectors are refined by subspace iteration after the first
iteration, and an item that fails the check takes a full eigendecomposition. `info["subspace_steps"]`
counts the iterations that tried, `info["full_eigh_steps"]` those that decomposed the item in full.

The two devices differ here. On CUDA a matrix product costs far less than a full decomposition, so
the check bounds the largest eigenvalue outside the subspace by `||C^8||_F^(1/8)`, and an item that
fails tries again after 0, 1, 3, 7 and then 15 full steps. On the CPU the two cost about the same:
the bound stops at `||C^2||_F^(1/2)`, and after three failures in a row the item takes full
decompositions to the end. The tolerance of the check is the same on both.

`auto` may therefore differ from `full`, which `eigen="full"` gives. Measured on an M4Raw slice over
40 iterations with the CUDA check (run on the CPU): 1.0e-4 of the k-space norm for `sake` (rank 40,
2 full decompositions) and 8e-5 for `loraks` (rank 60, 4). On the CPU check the subspace often fails
on M4Raw, and both settings then give the same result.

`loraks` is the same iteration on the LORAKS `S` matrix, which puts the mirrored conjugate k-space
beside the k-space and so gains from a smooth image phase. `rank` counts the real rank of `S`. All
coils share one matrix (P-LORAKS). The `C` matrix with a square window over all coils is the matrix
of `sake`; the calibrated form is `ac_loraks` below.

The mirror is taken about the k-space peak of each item, not about the centre of the grid: an echo
off centre is a linear phase which no window-sized filter undoes. The peak is the measured sample of
largest energy summed over the coils, in whole samples, reported as `info["mirror_centre_row"]` and
`info["mirror_centre_column"]`. Its 8 neighbours must be measured and no other sample may have the
same energy; else the call raises. A calibrationless mask therefore needs a measured 3 x 3 patch at
the peak. A sample whose mirror falls outside the grid has no partner there: that value is free,
kept from the previous projection, so it gets no phase constraint (`unpartnered_share`, as for
`ac_loraks`).

Against the element-wise definition of `S`, one iteration agrees to 2e-9 on odd sides. On even sides
it differs at the windows reaching the unpartnered row and column, by 1.4e-3 at 20 x 16 and 3.9e-6
at 64 x 64.

`giraf` (Ongie & Jacob 2017) minimises `1/2 ||M x - y||^2 + lam ||T(x)||_p^p`, `||.||_p` the Schatten
norm of the block-Toeplitz matrix `T(x)`, by reweighted least squares: `max_iter` sets of weights
with `cg_iter` conjugate gradient steps each. The windows wrap at the k-space edges, and with that
the Gram matrix `T^H T` and the penalty's gradient each take a few DFTs, whatever the number of
windows. `T(x)` is never formed and no rank is asked for. `p=0` is the log determinant, `p=1` the
nuclear norm. `lam=0` (the default) holds the samples; for noisy samples give a `lam` or a larger
`epsilon_min`. `lifting="coils"` puts the windows of all coils side by
side, as `sake` does. `lifting="gradient"` takes the windows of `k_h x` and `k_w x`, the paper's form for
a piecewise constant image, with `k / N` along each axis: differences per pixel, so an image with
pixels that are not square has its edges weighted per pixel and not per millimetre.

Where this is not the paper:

- **Several coils.** The paper treats one channel and leaves several to future work. Both liftings put
  the coils side by side in one matrix, which is our extension.
- **`lam` at small `p`.** The gradient of `lam ||T(x)||_p^p` carries a factor `p`; at `p=0` the penalty is
  half the log determinant and the factor is 1. So `lam` does not carry over continuously: `lam` at
  `p=0` acts as `lam / p` at a small `p`, 100 times as strongly at `p=0.01` as the same number there.
- **Units of `lam`.** The eigenvalues of `T^H T` are taken over the largest one of the data's, so the
  penalty is `lam top tr((T^H T / top + e)^(p/2))`.
- **The inner solves** use CG, not the paper's ADMM (in a float64 test both gave the same error for the
  same number of DFTs), and the grid is not padded for the wrap.

Which of the calibrationless methods is best depends on the data. Relative error of the RSS image, 4
coils, default options but for the rank:

| data, share sampled | zero filled | `giraf` | `giraf`, `p=1` | `sake`, best rank of 20, 40, 60 | `ac_loraks` | `pruno` |
|---|---|---|---|---|---|---|
| synthetic 96 x 96, random points, 0.42 | 0.144 | 0.010 | 0.036 | 0.009 | refused | 0.019 |
| synthetic 96 x 96, random lines, 0.53 | 0.112 | 0.033 | 0.054 | 0.032 | 0.036 | 0.042 |
| M4Raw 256 x 256, random points, 0.40 | 0.269 | 0.213 | 0.207 | 0.208 | refused | 0.188 |
| M4Raw 256 x 256, random lines, 0.45 | 0.202 | 0.194 | 0.178 | 0.176 | 0.201 | 0.298 |

The M4Raw calls took 0.7 s with `giraf` and 9.1 to 12.2 s with `sake` (50 iterations) on eight threads
of a Xeon E5-2680 v4. On `(1, 4, 256, 256)` a P100 takes 0.19 s, and 0.24 s with `p=1`: only the
first set of weights needs an eigendecomposition there. The later ones are one inverse at `p=0` and a
sum of 22 shifted inverses at any other `p` (relative error of the power under 3e-7); the host
decomposes every set at `p > 0`, which costs it about as much as an inverse. On noisy data
`giraf` at `p=0` fits the noise when it runs on: at 40 sets it was worse than at 20 on both masks,
and `epsilon_min=1e-3` or `p=1` was better. On the CPU the largest share of its time is the DFTs, on
the P100 the weights.

`mussels` reconstructs multi-shot diffusion data `(..., shots, C, H, W)` with maps: a gradient step
on SENSE, then the rank projection of the Hankel matrix with the shots as channels. `clear` needs no
maps: one image per coil, locally low rank across the coils (`llr` with the coils in the frames'
place).

## Redundant frames and learned dictionaries

These use no trained network: a fixed frame, or a dictionary taken from the scan itself.

`uwt_sense_pdhg` and `uwt_sense_admm` minimise `1/2 ||A x - y||^2 + lam R(x)`, `R` the l1 norm of the
undecimated (translation invariant) wavelet details of `x`, a detail of level `j` weighted by `2^-j`.
With that weight `R` is the mean of `l1_wavelet`'s penalty over every shift of the image, which removes
the blocks that a decimated transform leaves at its grid, and `lam` keeps its meaning. The frame is
Parseval before the weights (`sum |m|^2 = 1` at every frequency), the plane need not divide by
`2^levels`, and `K^H K` is one convolution. `shearlet_sense_pdhg` and `shearlet_sense_admm` take
shearlets instead: per scale, filters that lean by `k / 2^d` pixels per pixel for `|k| <= 2^d` in two
cones, `d = 1, 1, 2, 2, ...` from the coarsest scale, 32 bands for `levels=3` and 48 for 4. They code an
edge along its direction. Every filter has a finite support in the image. The system is a frame and
not a tight one: over the three filters and one to four levels the bounds of `sum |m|^2` are between
0.4 and 3.9. The bands are scaled to an upper bound of 1 and each is weighted by the norm of its filter.
The pair of `pdhg` and `admm` have one minimum; the choice is of speed. `rho` of the `admm` rows should
rise with `lam`: on M4Raw 0.1 to 0.3 was best for `lam` up to 0.005 and 1 to 3 at 0.02. A few
warm-started CG steps make those rows sensitive to rounding, as `tv_sense_admm` is: on M4Raw a change
of the last bit moved the image by 3e-6 of its peak after 15 iterations and by up to 6e-3 after 100.

- **Wrong when** the image is not sparse in the frame: at low SNR details below `lam` are lost, and at
  a large `lam` a shearlet reconstruction shows faint lines along its directions. The filters wrap at
  the edges of the plane. `threshold_approximation` adds the coarse band, whose weight is then small.
- **Checked against** a float64 NumPy problem whose filters are built in space (no DFT), solved by
  another primal-dual iteration with a dual lower bound; the undecimated bands against PyWavelets
  `swt2`; the shift average against PyWavelets `wavedec2` over all shifts.
- **Not the paper.** The shearlets have the digital shear, the scales and the cones of ShearLab 3D
  (Kutyniok et al. 2016) with a separable generator from an orthonormal wavelet, without its fan
  filter. Values of `lam` from ShearLab do not carry over, and the result has not been compared with
  ShearLab itself.

`dlmri` (Ravishankar & Bresler 2011) learns a dictionary from the overlapping patches of the image under
reconstruction: `max_iter` times it codes every patch with at most `sparsity` atoms (orthogonal
matching pursuit), refits the atoms, codes again and solves for the image that agrees with the coded
patches and, with the weight `nu`, the samples. It starts from cosines and draws nothing.

- **Wrong when** the data is noisy and `nu` is large (it then holds the noise), or when aliasing is
  coherent: a dictionary learns a repeated artefact as readily as an edge. It is not convex, the
  result depends on the start, the status is `max_iter` and `objective` is NaN.
- **Not the paper.** The atoms are refitted by the method of optimal directions (Engan et al. 1999), all
  at once by least squares with the codes fixed, and not by K-SVD, on which US 8,165,215 is listed as in
  force. All patches train the dictionary, not a random subset, several coils enter through their
  maps, and `error` is relative to the peak of the zero-filled image.
- **Checked against** a float64 NumPy version with `lstsq` for every patch and a dense image solve; its
  codes against scikit-learn's on real data.
- **Not reproducible to rounding.** Picking an atom is a comparison, and among the 65536 patches of a
  scan some are always near a tie. For a change of the last bit of the data an M4Raw slice moves by up
  to 1 % of its peak after the default 20 iterations (0.5 % in norm), and its error against the full
  scan by less than 0.0001. The CPU and a P100 differ by as much.

Relative error of the image against the full scan, one M4Raw slice (4 coils, 256 x 256, estimated maps),
each at the best of the tried settings, so the table compares models and not defaults:

| Method | T1 lines | T1 points | T2 lines | T2 points |
|---|---|---|---|---|
| zero-filled | 0.310 | 0.361 | 0.343 | 0.338 |
| `l1_wavelet` | 0.285 | 0.269 | 0.398 | 0.364 |
| `tv_sense_pdhg` | 0.228 | 0.221 | 0.243 | 0.215 |
| `uwt_sense_pdhg` | 0.235 | 0.218 | 0.277 | 0.241 |
| `shearlet_sense_pdhg` | 0.237 | 0.221 | 0.276 | 0.241 |
| `dlmri` | 0.219 | 0.227 | 0.270 | 0.233 |
| `sake` | 0.278 | 0.300 | 0.359 | 0.348 |

Lines keep every third with 20 central ones, points 33 % at random with a sampled centre. One slice per
contrast ranks nothing: total variation is as good here as any of them.

Three methods of this kind are left out because a patent on them is listed as in force (searched on
Google Patents in December 2026, which is not legal advice). The **fast discrete curvelet transform**:
US 7,840,625, to 2029; shearlets take its place. Reconstruction by **transform learning**: US 9,734,601,
to 2035; `dlmri` is the nearest method here. **ALOHA**, the completion of wavelet-weighted k-space by
low-rank block-Hankel matrices over a pyramid: US 9,978,160 and KR 10-1667141, to 2036 and 2035;
`sake` completes the unweighted k-space.

## Signals and denoising

`cadzow` takes free induction decays `(..., channels, 1, samples)` and iterates the rank projection
of their Hankel matrix. `hsvd` fits `rank` damped exponentials to one decay `(..., 1, 1, samples)`
and returns `frequencies_hz`, `linewidths_hz`, `amplitudes` and `phases_rad`, sorted by frequency;
with `remove_low` and `remove_high` the components in that band are subtracted from `signal`
(HLSVD). A decay without a fit (a rank-deficient system) gets NaN results and status `nonfinite`,
and the other decays of the call are not affected. Both eigen-solve a matrix of side `window` (default half the signal). The poles are found
on the host on either device. Both refine a subspace for the leading vectors and fall back to the
full decomposition where its acceptance test fails; `eigen="full"` always takes the full one.

`mppca` denoises an image series `(..., E, H, W)` with `E <= 1024`, patch by patch, and returns the
series with the noise `sigma` and kept `rank` per pixel. Each patch decomposes its smaller side, so
`min(E, block^2)` must be at most 32: with more than 32 images, `block <= 5`. `shifts="all"` averages
the shifts of the tiling and costs `ceil(block / stride)^2` single passes: 25 at the defaults,
9 with `stride=2`.

## Reweighted least squares

`irls` and `kt_focuss` (FOCUSS) solve a sequence of weighted linear systems by conjugate gradients:
the weights are `|c|^p` of the last coefficients `c`, `max_iter` counts the sets of weights and
`cg_iter` the steps for each. At `p=0.5` (the default) the penalty is `lam ||c||_1`, the objective
of `l1_image` and `temporal_fft`; above it the penalty is not convex and the result depends on the
start. No set of weights raises the objective, but a coefficient that is 0 stays 0, so the
convergence class is `none`. Where the data leave the minimum flat, as for `irls` on one
undersampled image, the objective is reached but the image is not unique: on one test problem `irls`
came within 3e-4 of `l1_image`'s objective with an image 51 % away. `residual` is that of the system whose weights are those of the
returned image. A relative `lam` multiplies `(max |A^H y|)^(2p)`. For `kt_focuss`, `x_ref=` takes a
baseline such as the mean over the frames; the motion about it is then what must be sparse.

A weight of 0 holds its coefficient at 0, so none may start there. Coefficients of `x_init - x_ref`
that are 0 start from those of the default start `x_ref + A^H (y - A x_ref)`, one gradient step from
`x_ref`; the others start from `x_init`. As 0 counts what is at most 1e-6 of the largest pixel of
`x_init`, `x_ref` and `A^H y`. Zeros of `x_init` are therefore no support constraint, unlike in
FOCUSS as published.

As optimisers of the temporal L1 penalty, `temporal_fft` is the cheaper: at `lam=0.002` and equal
numbers of `A^H A` its objective gap was 2 to 280 times smaller than that of `kt_focuss` at 22 to 55
applications, on five series. Which image is closer to the truth is undecided. At the best weight of
each, `temporal_fft` had the lower error on three synthetic moving discs (0.055 to 0.063 against
0.086 at 55 applications) and `kt_focuss` on three M4Raw repetitions (0.251 against 0.280, both at
`lam=0.05`). There `kt_focuss` was best at 22 applications (0.242) and worse with more.

`kt_blast` (k-t BLAST, with several coils k-t SENSE) solves the same system once, its weights from
`arrays["training"]`, a low-resolution series such as the filtered centre lines of each frame. It is
linear in the data for given training data. The mask must interleave a lattice over the frames
(`off_kt_lattice`), so that aliases fall where the training data are weak; a detail the training
data do not show is suppressed. `mu` is the variance of the noise. Use it only past the
acceleration the coils resolve: the prior biases towards the training data, and on one synthetic
series with four coils `cg_sense` had the smaller error at R = 3 (0.023 against 0.074) and
`kt_blast` at R = 4 (0.098 against 0.134).

`kt_pca` (k-t PCA, Pedersen 2009) is `kt_blast` with the DFT along the frames replaced by the principal components
of the training series, its left singular vectors (the frames by the pixels, no mean removed), each
item with its own. Where those components are the Fourier modes the two give the same image.
`components` keeps the leading ones, all by default: the prior already weights each by its energy at
every pixel. Without the prior, components given as a `basis` are `subspace_cg`. It suits a series
that is not periodic, such as the uptake of a contrast agent. The mask, `mu` and `x_ref` are as for
`kt_blast`. It agrees with an independent float64 closed form to 1.8e-7, but the paper was not
accessible and the equations have not been checked against it. On a synthetic uptake series (16 frames, 4 coils, each method at the best `mu` of one
grid) the error was 0.012, 0.026 and 0.037 at R = 4, 6 and 8 against 0.015, 0.036 and 0.059 for
`kt_blast`; on a disc that moves periodically `kt_blast` was better (0.111, 0.142 and 0.173 against
0.118, 0.144 and 0.175). 30 iterations of `(8, 4, 256, 256)` take 0.59 to 0.64 s on one
thread of a Xeon E5-2680 v4, 0.14 s on eight and 0.030 s on a P100; `kt_blast` 0.58 to 0.60 s, 0.14 s and
0.024 s.

TSENSE needs no method of its own: when the lines interleave over the frames, their average is fully
sampled and gives the coil maps, and `cg_sense` then takes the frames as separate problems.

```python
mean = kspace.sum(0) / mask.sum(0)              # (E, C, H, W) with mask (E, 1, H, W)
maps = espirit_maps(mean[None], acs_size=24)    # spectramr_io.csm_espirit
r = solvers.solve("cg_sense", kspace, mask=mask[:, 0], maps=maps, mu=1e-3)
```

Every line must be measured in some frame. What moves is blurred in the average, but its coil
sensitivities are not. On a synthetic moving disc with four coils and 12 frames the error against the
fully sampled series combined with the same maps was 0.031 at R = 2, 0.036 at R = 3 and 0.082 at R = 4.

## Methods that call a denoiser

`list_solvers(denoiser=True)` names three methods whose prox is a denoiser of yours, plug-and-play
(PnP) and regularisation by denoising (RED). They run through `steps`, which hands out each image and
waits:

```python
it = solvers.steps("pnp_fista", kspace, mask=mask, maps=maps, max_iter=50)
while it.running:
    it.step(denoise(it.point))     # complex64, the image's shape and device
r = it.result()                    # may be read between any two steps
```

| method | what `denoise` replaces or enters | algorithm |
|---|---|---|
| `pnp_fista` | `x = D(z - step A^H (A z - y))` | FISTA; ISTA with `momentum="none"` |
| `pnp_admm` | `z = D(x + w)`, `x` from a least-squares step | ADMM, `cg_iter` steps of CG each |
| `red` | finds `A^H (A x - y) + lam (x - D(x)) = 0` | CG on a fixed point, or `form="gradient"` |

No denoiser is included. If `D` is the prox of a function, the PnP methods minimise the objective
with that function: with a wavelet threshold `pnp_fista` is `l1_wavelet`, iteration for iteration.
Any other `D` has no objective, so `info["objective"]` is NaN and the convergence class is `none`.
`it.stat("step")` and `it.stat("rho")` give, per item, the numbers a prox needs: its strength is
`step` times the weight in `pnp_fista` and the weight over `rho` in `pnp_admm`. A denoiser of fixed
strength does not know them, so its result depends on `rho` or the step.

`red` in its form `fixed_point` is half-quadratic splitting with the fixed penalty `lam`: `z = D(x)`,
then the data step `argmin 1/2 ||A x - y||^2 + lam/2 ||x - z||^2`, which is ADMM without the dual. It
ends at the zero above and not at the minimiser of ADMM. Published schemes often start with the data
step on `A^H y`; `red` starts with the denoiser, so give it that first image as `x_init`.

After `n` steps `r.image` of `pnp_admm` is already the data step on the `n`-th denoised image, so
before the last step it is one data step ahead of `max_iter=n`.

The residual is the gradient mapping for `pnp_fista`, `||A^H (A x - y) + lam (x - D(x))||` for `red`,
both at the image that was denoised, and for `pnp_admm` the splits' change and the residual CG left.
A denoiser that returns a NaN ends its item as `nonfinite`, with its last finite image. The denoiser
runs without gradients. On the host `point` is a copy. On CUDA it is a view of the solve's
workspace, valid until the next `step`: nothing goes through the host, and every call must be made
on the stream the solve began on.

## Shapes

K-space is `(..., C, H, W)`. Every leading dim is a separate problem with its own step size, weight
and stopping, so a slice has the same result alone and in a batch (bit for bit on the host). The
maps `(..., C, H, W)` and the mask `(..., H, W)` have leading dims of 1 or k-space's. The mask holds
0 and 1; weights of the squared error go in `weights=`. `map_sets=True` reads maps
`(..., S, C, H, W)` and returns one image per set (soft SENSE, the two map sets of ESPIRiT); the
penalty of `l1_wavelet` is on the images of both. `solver_meta(name)["map_sets"]` says which methods
take them.

`adjoint=` takes `A^H y`, an image with mask and weights applied, in place of k-space. The iterates
are the same; without `y` there is no `data_residual` (NaN), and `objective` lacks the constant
`||y||^2 / 2`, which `info["objective_constant"]` states. A method that needs k-space refuses it.
An array of a method's own is one for the whole call, or, where `solver_meta` says `per_item`, one
per item with leading dims of 1 or k-space's. Where the row states its `shape` (`coupled` for every
coupled axis, `plane` for `H, W`, a number, or `any`), another shape is refused before the solve.

## Stopping

An item stops when its optimality residual falls to `tol`: `||r|| / ||A^H y||` for CG, the gradient
mapping `L ||z - x|| / ||A^H y||` for FISTA. CG's own residual is a recurrence
that drifts in float32: an item that passes with it is checked once more against `A^H y - (A^H A + mu) x`,
and only then has converged. The test runs every `check_every` iterations and after
the last, on both backends, and a stopped item is held. `tol=0` runs `max_iter`, passes nothing and reports the
residual of the returned iterate, measured in the last iteration. The host leaves the loop when every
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
`R`-th line takes `2 R + 1`, any other 5; `info["parameters"]` reports the values taken. On CUDA the Gram matrices and the solves stay on the
device; only the mask is read on the host. Patterns of fewer than 128 points are applied together.

`arrays={"calibration": c}` fits the kernels on other data of the same coils, `(C, h, w)` fully
sampled and at least as large as the window; the mask then needs no calibration block. One array
serves every item (its Gram matrix is formed once), or each item has its own. This is TGRAPPA
(Breuer 2005) for a series whose lines interleave over the frames: `solvers.temporal_calibration`
averages each sample over the frames that measured it, all frames or a sliding `window` of them, and
every frame is an item. The mask is then a lattice alone, whatever `sampling` says of the method. The kernels are fitted on all of it, so a smaller `size` is faster: with the
whole plane, `(8, 4, 256, 256)` takes 0.20 s on eight threads of a Xeon E5-2680 v4 with one shared
calibration and 1.07 s with one per frame, on a P100 0.09 s and 0.13 s; on the CPU the Gram matrix is the largest share.

```python
c = solvers.temporal_calibration(kspace, mask)      # (1, C, H, W) from (E, C, H, W), (E, H, W)
r = solvers.solve("grappa", kspace, mask=mask, arrays={"calibration": c})
```

The calibration must be fully sampled, and one that is not is refused: a zero-filled frame in its place
gave an error of 0.82 where the average gave 0.04. A position counts as measured when some coil is not
exactly zero there. Refused are a row or column without a measured position between others that have
some, one with a quarter or more of its positions missing between measured ones, and samples that span
less than the window. Zeros around the samples (padding, an elliptical shutter), a silent coil and a
few zeros of a noise-free phantom pass; a noise-free phantom with a whole line of exact zeros does not.
On CUDA the check reads the calibration on the host once.

`spirit` fits one kernel per coil over the whole window of all coils but its own centre, applies it
as a pixelwise coil matrix between two DFTs (the sum therefore wraps at the k-space edges), and
runs CG on `||(G - I) x||^2` over the unsampled values. With `dc_weight=w` the sampled values are
free too and `w ||M x - y||^2` is added. It needs at least as many calibration windows as a kernel
has unknowns. Its image-space kernels take `16 coils^2 h w items` bytes and a call above 8 GiB of
them is refused. With `arrays={"prior": p}`, an estimate of coil k-space, and `prior_weight=w` it
minimises `||(G - I) x||^2 + w ||x - p||^2` over the unsampled values instead: the kernels still come
from the samples alone, the samples are held, and the answer is unique at any reduction, so neither
`reduction_over_coils` nor `g_factor_p95` applies.

Both report, and with `strict=True` refuse on:

- `calibration_equations_per_unknown`, at least 2;
- `g_factor_p95`, at most 1.7: the 95th percentile over the object of the g-factor of the fitted
  interpolation weights (Breuer 2009), on a 32 x 32 grid. It is None where no lattice describes the
  mask outside its block (random 2-D masks) and where a class of missing points has no sample in
  the window. It is measured during the solve, so `check` shows None
  and reading it costs one host read after the solve. `spirit` reports the value of the `grappa`
  weights of the same mask. It can be under 1 and is not refused then: the ridge shrinks the weights
  where noise or a large `lam` dominates the fit, down to zero filling, whose value is `1 / R`. A value
  well under 1 therefore says that the missing samples are largely left out.

Both refuse a line mask whose outer reduction exceeds the coil count (`reduction_over_coils`).

`grappa_gfactor` returns the g-factor of the lattice kernels (Breuer 2009) at every pixel,
`(B, H, W)` float32, fitted as `grappa` fits them for the same `mask`, `lam` and window. It is
neither an upper nor a lower bound for the noise of `grappa`'s image: `grappa` also keeps the
calibration lines and fits other kernels beside them and at the grid's edges. Over 800 noise draws at
R = 2 and 3, default `lam`, the map was 0.26 to 1.36 times `grappa`'s own g-factor, pixel by pixel.
Each class of missing points is one convolution, so the combined image is `a(r)^T f(r)` of the
zero-filled coil images and, with `p` the coil combination, `Psi` the coils' noise covariance and
`F` the share of the plane on the lattice, `g = F sqrt(a Psi a^H / p Psi p^H)` (`F = 1 / R` where
the period divides the side). Where it does not, the convolution wraps across the edge onto another
phase of the lattice and the map is an approximation: map over exact 0.89 to 1.05 on two small
cases, down to 0.29 at R = 4 on 32 x 50 (mean 0.98). `maps` gives `p = conj(maps)` (without it, the
conjugate low-resolution coil images of the calibration block) and the map is 0 where they are zero;
`arrays={"noise_covariance": psi}` is a `(C, C)` Hermitian positive-definite `Psi` (identity if
absent). Refused: more reduction than coils, a window in which a class of missing points has no
sample, a mask that follows no lattice, and one whose lattice stops short of a border (partial
Fourier, unacquired edges), where the reconstruction is not the lattice kernel's. A fit that is not
finite is reported in `status`, as `grappa` does. Against 1000 pseudo-replicas of the same kernels
(standard error 1.6 % a pixel) it agrees; `tests/test_solvers_grappa_gfactor.py`.

```python
g = solvers.solve("grappa_gfactor", kspace, mask=mask).outputs["g_factor"]
g = solvers.solve(
    "grappa_gfactor", kspace, mask=mask, maps=maps, arrays={"noise_covariance": psi}
).outputs["g_factor"]
```

`vcc` and `vcc_maps` (Blaimer 2009) double the coils: `kspace` holds the coils and then
`conj(y_c(-k))`, `-k` at index `(2 (n // 2) - i) mod n`. A virtual coil is sampled at the mirrored
mask and every method here shares one mask between the coils, so the mask must be its own mirror
(on an even grid: a lattice whose spacing divides the grid, from line 0, and a centre block that
ends on lattice lines or is symmetric about the centre); otherwise the call raises. Per-coil
masks, which would take any lattice, are not supported. The virtual coil's sensitivity is
`conj(S_c) e^{-2 i phi}`, `phi` the image phase. `vcc` returns k-space, for `grappa`; on M4Raw at
R = 2 it brings nothing there (relative RSS error 0.1241 without, 0.1242 with). `vcc_maps` also
returns `maps` `S e^{i phi}` with their conjugates and `phase` `e^{i phi}`, for a SENSE method:

```python
r = solvers.solve("vcc_maps", kspace, mask=mask, maps=maps, smooth_phase=True)
x = solvers.solve("cg_sense", r.outputs["kspace"], mask=mask, maps=r.outputs["maps"]).image
x = x * r.outputs["phase"]
```

`smooth_phase` has no default: `vcc_maps` needs a smooth image phase and cannot check it (below),
so the call is refused unless the caller states it.

`phi` is 0 where the image is under 1/16384 of its peak. `phase="calibration"` takes `phi` from the calibration block (at least 8 lines of a subsampled
axis), `phase="maps"` says the maps hold it. `info["residual"]` is `||Im x|| / ||x||` of the
calibration image once `phi` is out, with `phase="calibration"` from the inner half of the block;
above `max_phase_residual` (0.3) the call raises. On M4Raw (R = 2, three slices, `cg_sense` at its
defaults, relative error of the magnitude):

| image phase | residual | without virtual coils | with |
| --- | --- | --- | --- |
| as acquired, taken from the calibration | 0.06 | 0.270 | 0.241 |
| as acquired, maps without it, limit lifted | 0.69 to 0.71 | 0.270 | 0.490 |
| added sine, 8 cycles (refused) | 0.41 to 0.46 | 0.268 | 0.321 |
| added sine, 4 cycles (refused) | 0.32 to 0.34 | 0.270 | 0.235 |
| added sine, 32 cycles (**accepted**) | 0.09 to 0.10 | 0.260 | 0.656 |

**The residual does not see phase finer than the calibration block resolves** (the last row; random
per-pixel phase also passes, 0.27 to 0.28, and gives 0.537 for 0.263). No limit separates these, so
this is why `smooth_phase=True` is the caller's statement and never assumed.

`spirit_pocs` is `spirit` by cyclic maps on the coil images: the kernels' prediction, then the
measured samples put back; the prediction is no projection, so it can diverge and `max_iter`
(default 20) is the regulariser. Both watch the change between cycles (`check_every`, default 1)
and end an item whose change rose at 5 tests in a row with the status `diverged`, giving back its
iterate of the smallest change. On a validation M4Raw slice with a random mask (123 of 256
lines, zero filled 0.198) `spirit_pocs` gives 0.152 at 5 and 10 cycles, 0.167 at 20, 0.577 at 50
and 1087 at 100; `spirit` itself rises from 0.158 at 10 iterations to 0.342 at 50. With uniform
R = 2 the error stays at 0.119 to 0.120.
`l1_spirit` puts a soft threshold of the wavelet details between the two, the magnitude taken
across the coils, `lam` a fraction of the item's largest zero-filled value. Both read the mask
only.

`sense_unfold` (Pruessmann 1999) is Cartesian SENSE for a mask of every R-th line along either
axis and no others, with R dividing that axis, R at most the coil count and 8, at most 32 coils.
It returns the image and the g-factor map of the same matrices; a set of pixels without any map is
0. Each set is solved in float64 with a ridge of 1e-6 of its mean diagonal. Where the maps are tiny
but not zero, as in the background of estimated maps, the solve divides noise by them: mask the
image by the maps' power. On a validation M4Raw slice at R = 2 the image is 0.108 from the fully
sampled least-squares image where that power exceeds half its peak (`cg_sense` 0.104). Calibration lines or an
irregular mask need `cg_sense`.

`grog` (Seiberlich 2007) grids samples off the grid with coil weighting: it fits the operators that
shift k-space by one sample along each axis on the array `calibration (C, h, w)`, raises them to
the fraction each sample is from its nearest grid point, and averages the samples of a point. It
takes `trajectory` and `image_shape` as the other rows off the grid, at most 32 coils, and returns
the gridded `kspace` with `counts`, the samples in each point; points without one stay 0. `h` is
applied after `w`; the two operators need not commute on measured data. The powers take the
phase of an eigenvalue within (-pi, pi] per sample, and a shift whose eigenvectors are close to
parallel is refused. It is proven on samples
of a known shift operator only, as the validation corpus has no non-Cartesian calibration.

`pruno` (Zhang 2011) takes the singular vectors of the calibration matrix under `threshold` of
its largest singular value as null kernels, and CG (the operator of `spirit`, with the normal
matrix of those kernels) finds the unsampled values on which they give least. It reads the mask
only; the centre block must hold at least as many `window_h x window_w` windows as the kernel has
unknowns. `threshold` is taken from 3e-3 to under 1, and a window needs a plane of at least
`2 window - 1` samples. The error depends on `threshold`, which sets how much of the noise counts as signal:
M4Raw's smallest singular value is 0.0245 of the largest, so under it no null kernel exists and
the call raises, naming the item; 0.05, the default, gives 0.122 at uniform R = 2 and 0.1 and
0.15 give 0.120.

`ac_loraks` (Haldar 2015) is `pruno` on the coils beside their mirrored conjugates, the S matrix of
LORAKS: the null kernels of the calibration block also hold the smooth image phase, so it fills
partial Fourier data that `pruno` cannot. The mirror is taken about each item's largest measured
sample, which must lie two samples or more inside the fully sampled block around it. The block that
calibrates is where the mask and its mirror about that sample both do. It takes the parameters of
`pruno`, with `threshold` 0.1 by default; on noiseless data a smaller one is better. The kernels are
of twice the coils, so they need four times the memory.

A sample whose mirror falls off the grid gets no phase constraint: its value there is free, an
unknown of the CG. `info["unpartnered_share"]` is the share of the unmeasured samples without a
partner, checked as a quality value (at most 0.25). With the echo off the grid's centre on the
partial mask it grows large and the method can end worse than zero filled. A window of a longer
acquisition (noiseless, 4 coils, 32 x 32, columns 10 to 31, defaults) gives an RSS error of 0.030
against 0.061 zero filled with the echo centred (share 0.13), and 0.080 against 0.044 with it three
columns off (share 0.71), 99 % of the k-space error in the columns without a partner.

On M4Raw (4 coils, five slices, RSS error against the full data) at the defaults:

| mask | zero filled | `ac_loraks` |
|---|---|---|
| R = 2, ACS 24 | 0.172 to 0.186 | 0.116 to 0.125 |
| R = 3, ACS 24 | 0.205 to 0.221 | 0.151 to 0.164 |
| columns from 96 (partial Fourier) | 0.096 to 0.108 | 0.091 to 0.103 |

Partial Fourier gains little on these data: the target is noisy and each mirrored line carries its
own noise. There the error also rises with the iterations (0.095 at 30, 0.103 at convergence on
slice 8) while the objective falls, so keep the default `max_iter`.

`slice_grappa` (Setsompop 2012; split: Cauley 2014) separates a simultaneous multi-slice plane,
fully sampled in plane (no mask is read), into at most as many slices as coils:

```python
r = solvers.solve(
    "slice_grappa", collapsed,  # (B, C, H, W): the sum of the shifted slices
    arrays={"calibration": acs,  # (B, S, C, h, w) or (S, C, h, w): centred crop of each slice
            "shifts": shifts},   # (S,): CAIPI shifts as fractions of the field of view
)
r.outputs["kspace"]              # (B, S, C, H, W), the shifts taken out
```

A shift `d` moves the image towards increasing index along `pe_axis`: the slice's sample at
frequency `m` from `n // 2` carries `exp(-2 pi i d m)`. `window_h`, `window_w` (odd) set the
kernel, `lam` the ridge. `split=True` fits every kernel on each slice alone, to pass its own and
reject the others; this lowers the sum of the two errors on the calibration block and raises the
total error, and on held-out data it need not lower the leakage. On M4Raw with a second repetition
as calibration (48 x 48), collapsing 2, 3 and 4 slices with shifts `s / S`, a NumPy prototype gave
relative RSS errors 0.14, 0.25, 0.38 (collapsed image as it is: 0.80, 0.98, 1.19); `split` changed
them by under 0.01 for 2 and 3 slices and raised the 4-slice error to 0.43.

`epi_ghost` (reference lines, Heid 1997) removes the Nyquist ghost of Cartesian EPI. Lines read
with the negative readout polarity carry the phase `a + b x` against the others (`x` the column from
`W // 2`); both numbers are fitted per segment and coil on reference lines read without phase
encoding, and every negative line is turned back by the whole phase:

```python
r = solvers.solve(
    "epi_ghost", kspace,  # (..., C, H, W), readout W, lines gridded and flipped to one direction
    arrays={"reference": ref},  # (S, C, L, W) or (B, S, C, L, W): L >= 2 readouts
)
r.outputs["kspace"], r.outputs["phase_offset"], r.outputs["phase_slope"]  # rad, rad per pixel
```

Lines alternate in polarity from +1 unless `polarity` `(H,)` and `reference_polarity` `(L,)` say
otherwise; with S > 1 segments, `segment` `(H,)` names each line's. The image keeps the positive
lines' own phase: half of the constant phase and of the echo shift between the polarities stays in it
as a smooth image phase, without effect on magnitudes. `phase_offset` is in (-pi, pi]; its value
modulo 2 pi does not change the correction.

The fit starts from the peak of the DFT of `z = conj(P+) P-`, padded to 8 W, and takes one weighted
least-squares step. `residual` is the weighted RMS of the phase left by the fit. It does not tell a
bad fit from a good one, and no value of the fit was found that does reliably at low SNR: judge the
reference by its SNR.

A coil with nothing to fit has `valid` 0 and is not corrected. An item with a segment without
any valid coil is `breakdown` (that segment's lines are left as they were); this includes a reference
whose lines of one polarity alone are zero. An item without any valid coil is `no_signal` with zero
k-space.

Reference lines of alternating polarity are weighted binomially (1, 3, 3, 1 for L = 4), so both
polarities have the same mean echo time and off-resonance does not read as a ghost. Another order is
accepted only if equal weights balance it. Two lines cannot be balanced: with L = 2 the phase that
off-resonance gains in one echo spacing is taken for part of the ghost. The reference is required:
navigator-free methods (Ahn & Cho 1987) are out of scope.

`sms_sense` is SENSE of such a plane: it minimises
`1/2 ||M (sum_s P_s F S_s x_s - y)||^2 + mu/2 ||x - x_ref||^2` over all slices at once by conjugate
gradients, `P_s` the shift of slice `s`. It needs the maps of every slice and no calibration data,
and the plane may be undersampled:

```python
r = solvers.solve(
    "sms_sense", collapsed, mask=mask,   # (B, C, H, W)
    maps=maps, map_sets=True,            # (S, C, H, W) or (B, S, C, H, W), at the slices' own places
    arrays={"shifts": shifts},           # (S,), as for slice_grappa
)
r.image                                  # (B, S, H, W), the shifts taken out
```

A shift `d`, a fraction of the field of view with `|d| < 1`, moves the slice towards increasing index
along `pe_axis`: its sample at frequency `m` from `n // 2` carries `exp(-2 pi i d m)`. BART's `fovshift`
moves the other way, so its shifts change sign here. A shift given in samples is refused, here and in
`slice_grappa`. No g-factor is reported: `quality` is empty.

Shifts that are whole samples of the grid, such as `s / S` when `S` divides the axis, make the moved
slices one SENSE problem with their maps as map sets, solved with one Fourier transform for each coil.
One shift between samples, such as 1/3 on 128, takes one for each slice and coil. On the host an
iteration then takes up to 1.7 times as long for 2 to 4 slices and 16 coils when the mask changes along
`pe_axis` alone, where the transforms along the other axis cancel, and 3 to 5 times under any other
mask. On CUDA the short form needs one of the lengths of `cg_sense`'s own kernels, such as 128 or 256.
`mu` is relative to the number of slices times the largest `sum_c |S_c|^2`, a bound of `||A||^2` whatever the shifts. Two M4Raw slices (four
coils) folded by simulation with shifts 0 and 1/2 came back at a relative error of 0.34 against
their own coil-combined images, 0.64 without a shift and 0.69 for the collapsed image as it is.

### Variants of GRAPPA

Three options of `grappa` change how its kernels are found. The defaults are the plain method, and
none of them goes with `arrays={"calibration": c}` or measures `g_factor_p95`, which describes the plain
weights.

`kernel="polynomial"` (nonlinear GRAPPA, Chang 2012) also gives the fit a constant and the products
`a(s)^2`, `a(s) a(s + 1)` and `a(s) a(s + 2)` of samples along the readout, both in the window. The
extra channels take up the bias that noise in the calibration lines brings. The paper gives neither
a scaling nor a ridge: here each kind is divided by its root mean square over the k-space plane, so
that `lam` weighs them alike. It needs about four times the calibration windows, which
`calibration_equations_per_unknown` measures.

`high_pass=c` (high-pass GRAPPA, Huang 2008) damps the lines about the centre by
`1 - 1/(1 + e^((k - c)/w)) + 1/(1 + e^((k + c)/w))` before the fit, `w` being `high_pass_width`, and
undoes it afterwards; measured samples are put back as they were. The paper uses `c = 13`, `w = 2`
with 64 calibration lines of 256. A cutoff wider than the calibration block fits the kernels on next
to nothing. Line masks only, and `c / w` at most 40.

`refits=n` (iterative GRAPPA, Zhao & Hu 2008) fits the kernels again on every measured line,
predicted from measured and filled ones, up to `n` times, each step damped to at most `refit_shrink`
times the last; it stops when that damped change of k-space is below 5e-4. The damping alone brings any
iteration to rest, so the status is `converged` only if the change before it, `info["residual"]`, is
below 5e-4 as well, else `max_iter`. On M4Raw (R = 2) it is still 0.03 when the damping ends the
refits. It was written from the authors' ISMRM
2007 abstract (no. 1744), as the paper could not be read, and differs from it in two ways: its preliminary stage on the central lines alone is left out, and the change is measured in k-space
(l2) rather than in the image (l1).

None of them is better everywhere. RSS error against the full data:

| data | zero filled | plain | `polynomial` | `high_pass=13` | `refits=5` |
|---|---|---|---|---|---|
| M4Raw, 4 coils, R = 2, 24 lines | 0.184 | 0.124 | 0.119 | 0.121 | 0.127 |
| M4Raw, R = 2, 8 lines | 0.248 | 0.134 | 0.159 | 0.162 | 0.138 |
| M4Raw, R = 3, 32 lines | 0.183 | 0.203 | 0.162 | 0.152 | 0.205 |
| simulated, 8 coils, no noise, R = 3, 8 lines | 0.211 | 0.095 | 0.122 | 0.108 | 0.012 |
| simulated, 8 coils, noise 1e-2 of the peak, R = 3, 8 lines | 0.173 | 0.147 | 0.162 | 0.130 | 0.106 |

The refits gain where calibration lines are few and the noise is low, and made every M4Raw case
measured slightly worse: the tenfold gain of the abstract is not one of noisy low-field data. Each
option agrees with a float64 NumPy version of the formulas above within 1e-5 of the peak
(`tests/test_solvers_grappa_options.py`).

### SMASH, PILS and PARS

`smash` makes the k-space of one composite image: a missing line is a combination of the coils'
samples on its nearest sampled line, `m` lines away, with weights that shape the coils' sensitivities
into the `m`-th spatial harmonic. `calibration` says where the weights come from:

| `calibration` | method | weights |
|---|---|---|
| `"maps"` (default) | SMASH (Sodickson 1997) | fitted to `maps`; the image is the object itself |
| `"auto"` | AUTO-SMASH (Jakob 1998) | one pair of sampled lines per harmonic, on a lattice with extra lines |
| `"vd_auto"` | VD-AUTO-SMASH (Heidemann 2001) | every pair of sampled lines; all sampled lines are kept |
| `"generalized"` | generalized SMASH (Bydder 2002) | `maps` cut to `harmonics`, all lines solved at once |

The last is `cg_sense` on the cut maps and equals it once every harmonic is kept. `auto` and
`vd_auto` read no maps and rebuild the composite `sum_c n_c y_c`; `arrays={"composite": n}` gives `n`,
which by default turns each coil by the phase of its k-space centre, so the mask must then sample the
centre line. Such a sum still cancels where
the coils' phases vary over the image. A border line farther from a sampled one than the widest gap
between sampled lines stays zero and is counted in `lines_without_source`.

It is wrong for an array that cannot form the harmonics. A head array whose coils surround the object
cannot: on M4Raw (4 coils, R = 2, 24 lines) the relative error of the complex image against the same
method on full data is 0.36 (`maps`), 0.44 (`auto`), 0.38 (`vd_auto`) and 0.27 (`generalized`), where
`cg_sense` has 0.17. Prefer `cg_sense` or `grappa` there.

`pils` (Griswold 2000) cuts each coil's aliased image to the box of `1 / R` of the field of view about
the coil's centre and returns `coil_images`. The centres come from the calibration lines or from
`arrays={"centres": c}`, in pixels that count from 0. It is exact when no coil sees more than its box (tested on
simulated coils) and wrong by whatever a coil sees outside: on M4Raw, whose four coils see
the whole head, the RSS error at R = 2 is 0.39, worse than zero filling (0.18). `info["residual"]` is
the share of the calibration lines' energy that lies outside the boxes, NaN without at least `R + 1`
such lines. Few lines blur the energy over the edge of a box, so that coils that see nothing else still have a
share: 0.17 in a simulation with 9 lines, boxes of 8 pixels of 32. It is an energy, so its square root
compares with an image error: M4Raw has 0.10, and the error above. It is no error bound, and the status is
`converged` whatever it says.

`pars` (Yeh 2005) computes GRAPPA-like weights from the coil maps: each missing sample of a coil is
the ridge solution (`lam`) over all samples within `kspace_radius` of it. Any Cartesian mask will do
and no calibration lines are needed. The radius must reach a sample from every missing point
(`holes_without_sources`), and errors of the maps go straight into the weights, so small values of
`lam` cost more here than in `grappa`: on M4Raw (R = 2, 24 lines) the error is 0.128 at the default
0.01, 0.137 at 1e-3 and 0.171 at 1e-4 (`grappa` 0.124). With R = 2 and no calibration line at all it is
0.140 against 0.576 zero filled.

### Lines interleaved over the frames

`unfold` takes a series `(..., T, C, H, W)` whose mask moves over the frames, and returns the k-space of
every frame.

Two methods for such series are left out as a precaution, without a legal opinion, because Google Patents
lists patents near them as active. For k-t GRAPPA (Huang 2005) these are US 8,116,541 B2 (2030), on one
set of weights from calibration data of several time points, and US 8,150,491 B2 (2031), on one kernel
geometry over lines and frames; for through-time radial GRAPPA it is US 8,542,012 B2 (2031). `grappa`
with `solvers.temporal_calibration` and `kt_blast` take interleaved Cartesian series.

`unfold` (Madore 1999) moves the offset of the lattice from frame to frame, which gives each alias a
temporal frequency of its own, and removes a band about it: `stopband` is its full width in cycles per
frame, `transition` the rise on either side. It works with one coil. A still object comes back to
rounding, as does a change slower than half the stopband; a change near the alias
frequencies is lost with the aliases, and at R = 2 one at the highest frequency is replaced by its alias.
Calibration lines are refused, as the filter takes every sample for one of the moving lattice.

The repository's data hold no dynamic series, so it was checked on simulated ones and on one
M4Raw slice repeated as a simulated still series, never on a measured dynamic acquisition.

Times in ms (median of 5; simulated k-space of 8 items or 16 frames, 8 coils, 256 x 256; R = 3 with 24
lines, `pils` and `unfold` R = 4) on a Xeon E5-2680 v4 and a Tesla P100:

| call | 1 thread | 8 threads | P100 |
|---|---|---|---|
| `grappa` | 2183 | 969 | 44 |
| `grappa`, `kernel="polynomial"` | 13629 (n = 2) | 5675 | 757 |
| `grappa`, `high_pass=13` | 1207 | 539 | 36 |
| `grappa`, `refits=5` | 25636 (n = 1) | 5141 | 275 |
| `smash`, `maps` / `auto` / `vd_auto` | 586 / 57 / 62 | 89 / 32 / 39 | 9.4 / 3.3 / 3.3 |
| `smash`, `generalized` | 1453 | 255 | 63 |
| `pils` | 137 | 97 | 72 |
| `pars` | 1266 | 270 | 116 |
| `unfold` | 150 | 30 | 6.0 |

## Coupled axes, arrays and outputs

`solver_meta(name)` also says which leading dims a method solves together (`coupled`: echo, frame,
b-value, ...; the last leading dims of the data), which `arrays` of its own it reads
(`solve(..., arrays={"te": te})`), what it returns (`outputs`, with units, all in `r.outputs` by name) and which
regimes and task it serves (`workflows`, `task`). `joint_l1_wavelet` couples frames, the
partial-Fourier methods return coil images, `grappa` and `spirit` coil k-space
(`r.outputs["kspace"]`), and the other methods of the first two tables couple nothing, read no array
and return one image, so they reconstruct the images of any regime but
spectroscopy one by one.

`needs_phase` says whether magnitude images may be the data: `none` (they may), `sign` (real values
with their sign, or complex ones: `t1_mp2rage`, `t1_ir`, `b1_dam`, `b1_afi`, field maps,
concentrations), `complex`, or
`as_model` (whatever the caller's dictionary or design holds: `linfit`, `mrf_match`,
`mrf_match_svd`). `magnitude_when` is `None` or the parameter and value under which magnitudes will
do after all: `("data", "magnitude")` of `t1_ir`. `b1_dam` and `b1_afi` read the magnitudes and use
the sign only to refuse an angle past their branch: magnitudes give the same maps where the achieved
angle stays below 90 degrees (`b1_dam`) or `arccos(-tr1 / tr2)` (`b1_afi`), and elsewhere a smaller
angle that is `valid`. **No solver refuses magnitudes itself**: signed
images of tissue that has recovered by the first inversion time hold no negative value either, so
the values do not tell the two apart, and the wrong maps come back `valid`. Check the field against
what the data is before the call.

## Field maps

The methods of `solvers/field/` map a field or phase to another. The data is complex64 as
everywhere: a real field is its real part (the imaginary part must be 0), a phase is the argument.
An image-domain volume is `(..., D, H, W)`, a plane `(..., H, W)`; the region of interest is
`mask=`. Outputs are float32, by name in `r.outputs`. CPU and CUDA run the same method.

| method | returns | notes |
|---|---|---|
| `qsm_tkd` | `chi` | truncated division by the dipole kernel; `truncation="zero"` is gan_mri's, `"clip"` Shmueli's |
| `qsm_l2` | `chi` | closed form with a gradient penalty `beta` |
| `unwrap_ls` | `phase`, `residues` | 2-D least squares; `rhs="laplacian"` is gan_mri's periodic form, `congruent=True` adds only multiples of 2 pi |
| `unwrap_ls_3d` | `phase`, `residues` | the same over a volume |
| `unwrap_quality` | `phase`, `residues`, `regions`, `breaks` | 2-D region growing by quality (Herraez 2002); adds only multiples of 2 pi, keeps to the mask |
| `unwrap_quality_3d` | `phase`, `residues`, `regions`, `breaks` | the same over a volume (Abdul-Rahman 2007) |
| `pc_unwrap` | `velocity`, `residues` | velocities `(..., T, H, W)` past `venc` (required), unit of the data |
| `pdf` | `local_field` | background removal by CG over the dipole operator, stopped early (`tol=0.1`, `max_iter=30`); `weights=` weigh the fit |
| `vsharp` | `local_field`, `eroded_mask` | variable-radius spherical means (Li 2011; `radii` in whole mm, voxel sizes required); no deconvolution |
| `pc_background` | `corrected`, `background` | polynomial of order 0 to 3 fitted on static tissue (`mask=`), per plane |
| `pc_background_3d` | `corrected`, `background` | the same over a volume |

`qsm_*`, `pdf` and `vsharp` need `voxel_z`, `voxel_y`, `voxel_x` (mm); the field direction `b0_z`, `b0_y`, `b0_x` is the
slice axis unless given. `chi` is in the unit of the field: divide a field in Hz by
`gamma B0 / 1e6` for ppm. The sign of the dipole kernel is that of gan_mri, `1/3 - k_b^2/|k|^2`; on the Nyquist planes it is
averaged with its mirror, so a tilted field still maps real volumes to real volumes.

`pdf` regularises by stopping. A tighter `tol` or more steps than the default leave the range in which its map is
reproducible: from about step 20 float32 CG drifts from float64 CG, by up
to 12 % of the peak of the map on a P100 and 8 % on the CPU, and the error against a known field does not fall.

Background removal on a phantom (48x56x52, 1 mm, five spheres inside an ellipsoid, a source block outside it;
error norm over local-field norm, 7.50 with nothing removed):

| region | `pdf`, default | `pdf`, 50 steps | `vsharp`, default radii |
|---|---|---|---|
| the whole mask (35256 voxels) | 0.456 | 0.450 | not given: it drops the rim |
| the voxels `vsharp` keeps (22208) | 0.245 | 0.253 | 0.437 |

A second phantom: 0.361 and 0.197 for `pdf`, 0.381 for `vsharp`. Most of `pdf`'s error lies at the rim of the mask.

`vsharp` tests every sphere against the mask it was given, and a sphere that leaves the volume is not
inside. gan_mri's `vsharp_background_removal` tests against what the larger radii have left, which
leaves untouched holes, takes voxel radii and repeats edge values.

`unwrap_quality` and `unwrap_quality_3d` add whole turns along the strongest pairs of neighbours. The
strength of a pair is the sum of its voxels' reliabilities, `1 / rms` of the wrapped second
differences through the voxel or, with `reliability="magnitude"`, `|data|`. The strongest pairs join
first, into a maximum spanning forest: that is where region growing from any seed ends, so the
result has no seed or order and is the same on CUDA. A least-squares solve spreads the error of a
residue over the volume; here it stays along one path. Voxels where the mask or the data is 0 are
not read and come out 0. **Every connected region is moved by whole turns to the mean closest to 0,
so the turns between two regions are not known**: `regions` counts them. The phase is wrong where
two neighbours on the path differ by more than half a turn. `breaks` counts the neighbours that the
result leaves more than half a turn apart: 0 means that every path gives this result. `residues` 0 does not:
a phase that turns around a hole of the mask has a cut but no face to count. Proof: a sequential region growing (NumPy, float64, a heap) from
several seeds gives the same turns at every voxel, on noisy phantoms and on the phase of an M4Raw
coil image, and scikit-image's `unwrap_phase` gives them on phantoms. Times (Xeon E5-2680 v4, one and
eight threads, P100): four planes of 320 x 320 in 0.17 s, 0.05 s and 0.003 s; a volume of 32 x 192 x 192
in 0.87 s, 0.44 s and 0.008 s.

The least-squares unwrapping methods solve over the whole volume: `mask=` only crops the result, so noise outside
it can corrupt the inside. `unwrap_ls*` refuse data with voxels that are exactly 0 (masked-to-zero
input); `pc_unwrap` cannot tell a zeroed velocity from a still one. `pdf` refuses a mask that leaves
no voxel outside, `vsharp` one in which no sphere fits, and `pc_background*` a mask of static tissue
that does not determine the polynomial; `pc_background_3d` therefore needs more slices than the
order, so one or two slices refuse at the orders they cannot carry. `residues` counts inside the
mask only.

## Fields, water and fat, shots

| Method | Outputs | What it solves |
| --- | --- | --- |
| `b0_multi_echo` | `b0`, `valid`, `alias_limit` | off-resonance of several echoes (`te=`), Hz, with one common `r2star` |
| `ideal` | `water`, `fat`, `fat_fraction`, `b0`, `r2star`, `valid` | water and multi-peak fat (`te=`, `fat_frequency=`, `fat_amplitude=`); the field map is median-smoothed over `n_smooth` passes to remove swaps |
| `dixon_two_point` | `water`, `fat`, `fat_fraction`, `b0`, `valid`, `alias_limit`, `swap_limit` | water and multi-peak fat of two echoes, by region |
| `ideal_smooth` | `water`, `fat`, `fat_fraction`, `b0`, `r2star`, `valid`, `residual` | the same for 3 to 16 echoes with one smooth field per connected object |
| `qsm_tv` | `chi` | total variation by ADMM, `lam` |
| `medi` | `chi` | wrapped phase, edge-masked total variation, a fixed number of Gauss-Newton steps (never `converged`); `chi` is 0 where `W` is |
| `b0_tikhonov` | `b0` | phase difference of two echoes `delta_te` apart, gradient penalty `gamma` |
| `muse` | `image`, `shot_phase` | multi-shot diffusion: per-shot CG-SENSE, smoothed phase, then one joint solve (`shot=` names each line's shot) |
| `pc_cd_sparse` | `image` | L1 of the image and of the difference of the two encodings, by PDHG |

`ideal` refuses echo times and peaks that cannot tell water from fat.

`dixon_two_point` separates water and fat of two echoes at any two echo times (Eggers et al., 2011):
images `(..., 2, H, W)`, one coil or combined with the phase kept, `te=`, `fat_frequency=` and
`fat_amplitude=` as for `ideal` but divided by the sum of the amplitudes, and `noise_sigma`. Three
and more echoes are `ideal`'s, so there is no three-point method. The two magnitudes leave two pairs
`(W, F)` and with them two phasors of the field, and the paper leaves the choice between them open.

Here it spreads from neighbour to neighbour, like Ma's region growing (2008) but in an order that
does not depend on a seed: each pair of voxels up to two pixels apart in a row or column gets a
strength, by how much closer its phasors come under one pairing of the candidates than under the
other, times the signal of both. The strongest pairs join first, into a maximum spanning forest,
which is the same on every device. One choice is left per region, and all voxels of a region vote on
it: first for the phase closer to 0, then, twice, for the phasors within `window` (32) pixels, so a
small region follows a large one beside it. A region without a lead of 5 % of its votes is not
`valid`. The phasor is averaged over `smooth` (2) and the two complex equations are solved for
`water` and `fat`, which keep the phase of the first echo. `r2star` (1/ms, default 0) scales both
echoes back to `t = 0`. A voxel is `valid` when its energy is above noise at `significance` and its
phasor lies within `max_residual` (0.3), beyond noise, of its neighbourhood's.

**What decides is the mean field of a connected object, not its range.** `swap_limit` is half the
distance between the candidates of pure water or fat, in Hz: 214 at 3 T and echoes 1.15 and 2.3 ms.
A region whose mean `b0` lies past it is returned with water and fat exchanged and is `valid`: two
echoes cannot tell. The mean is that of the phasors, so an object whose field spans more than `2
alias_limit` is not valid either, or swapped. Share of a disc that is swapped and valid at an SNR of
100, 320 x 320, before the regions and with them:

| field across the disc (3 T) | 1.15, 2.3 ms | 1.3, 2.3 ms | 2.4, 3.6 ms |
| --- | --- | --- | --- |
| 10 to 190 Hz | 0 %, now 0 % | 0 %, now 0 % | 0 %, now 0 % |
| 20 to 380 Hz | 43 %, now 0 % | 15 %, now 0 % | 48 %, now 0 % (none valid) |
| -20 to -380 Hz | 44 %, now 0 % | 38 %, now 0 % | 36 %, now 0 % |
| -270 to 270 Hz | 0 %, now 0 % | 0 %, now 0 % | 5 %, now 0 % |
| -540 to 540 Hz | 48 %, now 0 % (none valid) | 32 %, now 0 % | 43 %, now 0 % (none valid) |
| 30 to 570 Hz | 70 %, now 100 % | 45 %, now 88 % | 68 %, now 91 % |

`b0` is wrapped to `alias_limit = 1 / (2 dTE)`; the object may pass it. Echoes at which fat has the
same in-phase part are refused. Proof: a NumPy reference that finds the candidates with `np.roots` and
joins the pairs one by one, and six-peak phantoms with noise.

`ideal_smooth` takes 3 to 16 echoes `(..., E, H, W)`, `noise_sigma` and the arrays of `ideal`. Its field
minimises the fit of water and fat over the whole object plus `lam / 2 |grad f|^2` (Funai et al.,
2008; Lin and Fessler, 2020), `lam` over the mean curvature of the data. The minimum has many
neighbours, so the start decides: the one frequency that fits a connected object best, then a penalty
as stiff as the object, relaxed by 4 at a time down to `lam` (0.1). The steps minimise parabolas that
lie above the objective, by CG, so they never raise it. `newton` steps at the end refine field and
`R2*` of each voxel alone. A voxel that moves by more than a quarter of the field's period, or decays to nothing
within the echoes, ran off and is not valid; with 3 echoes the six numbers fitted leave no residual. Six-peak fat, SNR 100, 320 x 320, share of the object that is exchanged and
`valid`; the first two echoes for `dixon_two_point`:

| object and field (3 T; 1.15, 2.3, 3.45 ms) | `dixon_two_point` | `ideal` | `ideal_smooth` |
| --- | --- | --- | --- |
| a disc cut in four, 0 to -400 Hz | 72 % | 2 % | 0 % |
| two discs, 0 and 280 Hz | 50 % | 1 % | 0 % |
| 90 % fat with squares of water, 120 Hz | 0 % | 25 % | 0 % |
| the other 15 of the review of `dixon_two_point` | 0 % | 1 to 25 % | 0 % |

It is also 0 % on all 18 with six echoes and at 1.5 T. The field is off by 1.3 Hz rms or less. It fails,
and `valid` does not tell, in the cases below. **Look at `residual`**, the root of the sum of squares over the
echoes: near `noise_sigma sqrt(2 E - 5)` where the model holds. A field in the wrong place leaves regions
well above it (a decay that `r2star` leaves out raises it too), but at a low SNR with three echoes only the
mean over a region shows it, and an exchange that fits the echoes as well leaves nothing.

- **the field changes by more than about 0.4 / dTE inside one object** (350 Hz at 3 T and 1.15 ms; 0.2 to 0.4
  / dTE with six echoes): parts of it then lie a period or an exchange away. At 0.6 / dTE a third to two
  thirds of the object is wrong.
- the object is water or fat alone: two fields fit it nearly equally, and the one closer to 0 is taken.
- three echoes far apart decay: with `R2*` 50/s, SNR 20 and 2.3, 4.6, 6.9 ms at 1.5 T, 8 of the 18
  objects are exchanged in part or whole without `r2star` (1/ms, common) and none with it.
- the field jumps inside an object, as at air: the jump is smoothed over about `sqrt(lam)` pixels.

Proof: SciPy's L-BFGS on the residual itself, from the true field, ends within 0.05 Hz, and on rows of
voxels whose field keeps to that range dynamic programming over all fields finds no lower minimum. Four slices of
320 x 320 with three echoes take 6.5 s on one thread of a Xeon E5-2680 v4, 1.2 s on eight and 0.18 s on a
P100 (`ideal`: 24 s, 3.0 s and 0.17 s).

**There is no graph cut.** Choosing each voxel's field among candidates with a combinatorial
optimiser and a smoothness term (Hernando et al., 2010) reads on US patent 7,952,353 B2, in force
until November 2029. `ideal_smooth` holds one continuous field and no candidates.

## Samples off the grid

`cg_sense_nufft`, `gridding`, `l1_wavelet_nufft`, `l1_image_nufft`, `cg_sense_b0` and `conjugate_phase` read k-space
`(..., C, M)` and `arrays={"trajectory": ...}` of `(2, M)` radians per voxel (row 0 on the first
image axis), with leading dims of 1 or k-space's for a trajectory per frame. The image size comes
from the maps or `image_shape=(h, w)`. A density compensation goes in `weights=` `(..., M)`; a mask
is refused. The normal operator is the NUFFT's Toeplitz embedding. `gridding` returns
`S^H N^H (w y) / sum w` with `w` from Pipe-Menon iterations (`density="pipe"`) or `weights=`
(`density="given"`). The sum normalises the point spread function's peak to 1,
so the image's scale depends on the k-space coverage (1.26 times the object's on an 80-spoke radial
case, 1 on the full grid). Every method off the grid measures `samples_per_pixel` (coils x samples
with weight / pixels, at least 1) and `extent_radians` (largest `|k_i|`, above 0.5: a trajectory in
cycles per voxel fails it); `strict=True` raises on them. `cg_sense_nufft` also takes `adjoint=b`.

`cg_sense_b0` also reads `field_map` `(..., H, W)` in Hz and `sample_times` `(M,)` in seconds.
Sign of `field_map`: a positive value adds phase with time after excitation. A map measured with
the opposite convention must be negated. The
signal is `y(t) = sum_r S x exp(+i 2 pi f t) exp(-i k(t) r)`, computed by time segmentation with
`segments` NUFFTs; `4 max|f| T + 2` segments over a readout of `T` seconds is safe. The normal
operator has a Toeplitz kernel for each pair of segments, `16 L (L + 1) h w` bytes for each distinct
trajectory, weights and field map (75 MB for 8 segments at 256 x 256). With more than 16 segments or
more than 1 GiB of kernels it is the forward and then the adjoint: slower, equal to rounding and the
NUFFT's window error.
`conjugate_phase` reads the same arrays and returns the weighted adjoint of that system over
`sum w`, `density` as for `gridding`: no iterations, and the blur it leaves grows with the field's
gradient.

`grasp` solves a series of frames together, each on its own trajectory: k-space `(..., E, C, M)`,
`arrays["trajectory"]` `(E, 2, M)`, objective `1/2 ||W^(1/2) (N S x - y)||^2 + lam sum |x_(t+1) - x_t|`.
Sort golden-angle spokes into frames of equal length first; the frame length is yours to choose.
Condat-Vu iterates on the operator divided by its norm, so `sigma` does not depend on the units of the
data or on how many samples there are. `boundary="periodic"` also takes the difference from the last
frame to the first, for binned cardiac phases, and is BART's `pics -R T:1024:0:`. A penalty on
differences lowers the contrast of what changes. `xd_grasp` takes two axes of
frames, `(..., R, E, C, M)` with a trajectory `(R, E, 2, M)`, and a weight and a `boundary` for each:
`lam` between the E frames and `lam_motion` between the R motion states. Sorting the spokes by a
motion signal is the caller's. Each frame has its own Toeplitz kernel:
`32 h w` bytes per frame, next to `8 C E h w` for each set of coil images.

On the CPU the planes of all frames share the threads. One frame after the other, `cg_sense_nufft`
with a trajectory per frame took 0.30 s in place of 0.16 s (16 frames, 1 coil, 8 threads).

## Coil maps estimated with the image

`nlinv` takes undersampled Cartesian k-space and a mask, and no maps. It solves for the image and
Sobolev-smooth coils by `newton_steps` iteratively regularised Gauss-Newton steps, from image 1 and
coils 0 with the penalty about 0, and returns `image` (times the coil root-sum-of-squares) and
`maps` `(..., C, H, W)` (over it). A global phase is not fixed by the data.

**How many steps.** `newton_steps` is the regularisation, and the best number depends on the noise.
A `data_residual` (returned per item, relative to the measured samples) above the noise level means
the data is underfit. It is not a stopping rule: it falls in stairs, not evenly, and the best image
can have a residual below the noise level, so choose the number of steps on validation data.

Measured on one M4Raw subject only (0.3 T, 4 coils, test subject 2022061203, T1, slice 8, R = 2 with
24 centre lines, the unacquired lines left out of the mask; thermal noise, estimated from the k-space
corners, about 0.24 of the samples' norm). The error is that of the root sum of squares over coils,
relative to the fully sampled one of the same repetition, or of the mean of repetitions 2 and 3:

| `newton_steps` | `data_residual` | error, same repetition | error, repetitions 2 and 3 |
|---|---|---|---|
| 6 | 0.72 | 0.735 | 0.726 |
| 8 (the default) | 0.29 | 0.292 | 0.284 |
| 9 | 0.20 | 0.215 | 0.210 |
| 10 | 0.20 | 0.187 | 0.221 |
| 11 | 0.18 | 0.162 | 0.197 |
| 12 | 0.17 | 0.177 | 0.213 |
| 14 | 0.17 | 0.216 | 0.260 |
| zero filled | | 0.184 | 0.206 |
| `grappa` | | 0.124 | 0.169 |

The default underfits these data. Against the independent repetitions the best `nlinv` is about zero
filling, and `grappa` is better. BART's `nlinv` gives the same images (to 8e-7 of the image at 8
steps).

A tighter `cg_tol` does not fit faster: from coils 0, accurate steps alternate between an image and
coils near 0 before they start to fit. At `cg_tol=0.01` the residual is 0.81 after 8 steps and 0.17
only after 14, as with BART's `nlinv --cgtol 0.01`.

Each step's CG stops at `cg_tol` and makes each new residual orthogonal to the last
`min(cg_iter, 30)` by one block Gram-Schmidt pass. `early_exit` is that of the iterative methods: the
step ends once every item has stopped, by default on the host only, and the result is the same. Without that, float32 loses conjugacy after about
10 iterations and the image follows the rounding, by up to 8e-3 of the peak on M4Raw at 11 Newton
steps. With it, the image is within this fraction of the peak of a float64 solve, and of the other
backend's:

| `newton_steps` | bound |
|---|---|
| up to 8 (the default) | 5e-5 |
| 11 | 1e-4 |

The kept residuals are on the data's device for the whole solve: `8 (1 + coils) h w` bytes each per
item, so 30 of them take 79 MB for 4 coils at 256x256 and 418 MB for 16 coils at 320x320.

ENLIVE (several map sets) is `enlive`, under its own name, below.

Data whose k-space peak is off the grid centre converges slowly, here as in BART's `nlinv`.

`nlinv_temporal` is `nlinv` on a series `(..., T, C, H, W)` with a mask per frame `(..., T, 1, H,
W)`: each frame starts at `temporal_damping` (0.9) times the frame before and is penalised about
it, all frames on one scale (their root-mean-square norm is 100). Every frame takes `newton_steps`
steps. It returns `image (..., T, H, W)` and `maps (..., T, C, H, W)`. A frame needs its own
sampled centre.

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
| `r2star_b0_lm` | `s = c exp((-R2* + i 2 pi f) TE)`, complex echoes, `3 <= E <= 64` | `te` ms, increasing | `r2star` 1/ms, `b0` Hz, `s0`, `phase0` rad, `reason`, `iterations`, `_var` on request, `alias_limit` | SciPy `least_squares`, noise spread |
| `t1_vfa` | `S / sin a = E1 S / tan a + M0 (1 - E1)` | `flip_angle` deg, `b1 (H, W)` optional; `tr=` ms | `t1` ms, `m0`, `r1`, `reason`, `iterations` | NumPy line fit |
| `t1_vfa_lm` | `S = M0 sin a (1 - E1) / (1 - E1 cos a)` | as above | and `t1_var`, `m0_var`, `r1_var` on request | SciPy `least_squares` |
| `dti_wls` | `ln S = ln S0 - b g^T D g`, weights `S^2` | `b_values` s/mm^2, `directions (E, 3)` | `md`, `fa`, `ad`, `rd`, `eigenvalues` (3), `direction` (3), `tensor` (6: xx yy zz xy xz yz), `s0` | NumPy weighted fit and `eigvalsh` |
| `ivim_segmented` | `S = S0 (f e^{-b D*} + (1 - f) e^{-b D})`: `D` above `b_split`, then `D*` | `b_values` s/mm^2 | `f`, `d`, `d_star` mm^2/s, `s0`, `reason` | planted |
| `ivim_lm` | the same, all four fitted together | as above | and `_var` on request | SciPy `least_squares` |
| `tofts_linear` | `C = (Ktrans + kep vp) I[Cp] - kep I[C] + vp Cp` | `time` s uniform, `aif` | `ktrans` 1/s, `ve`, `vp`, `kep` 1/s, `reason` | NumPy `lstsq` in float64; a finely integrated curve |
| `tofts_lm` | `C = Ktrans (Cp * e^{-kep t}) + vp Cp` (gan_mri `extended_tofts_forward`) | as above; `vp=False` for standard Tofts | and `_var` on request | SciPy `least_squares` |
| `gamma_variate_fit` | `A (t - t0)^alpha e^{-(t - t0) / beta}` | `time` s uniform | `amplitude`, `t0` s, `alpha`, `beta` s, `reason` | SciPy `least_squares` |
| `dsc_svd` | `C = CBF dt (AIF conv r)` by truncated SVD, block-circulant by default | `time` s, `aif` | `cbf` 1/s, `cbv`, `mtt` s, `tmax` s | NumPy SVD |
| `amares` | `sum_k a_k e^{i(2 pi f_k t + phi_k)} e^{-pi dnu_k t}`, `K <= 8`, `N <= 4096` | `initial (K, 2)`, `ties (K, 4, 3)` optional; `dt=` s | `amplitudes`, `frequencies_hz`, `linewidths_hz`, `phases_rad`, `crlb (K, 4)` | SciPy `least_squares` |
| `quest` | `e^{i phi} sum_m a_m b_m(t) e^{(2 pi i s_m - pi d_m) t}`, `a_m >= 0`, `M <= 32`, `N <= 4096` | `basis (M, N)` complex; `dt=` s, `basis_dt=` | `amplitudes`, `shifts_hz`, `broadenings_hz` (M each), `crlb (M, 3)`, `phase_rad`, `baseline (N)` with `subtract_background` | SciPy `least_squares`; simulated metabolites |
| `spectrum_basis_fit` | the real part of the phased spectrum in a ppm window: the same signals and a spline baseline | as above, and `f0_mhz=`, `ppm_centre=` | as above, and `phase_slope` rad/ppm, `baseline (N)` over the spectrum | SciPy `least_squares`; simulated metabolites |
| `mrf_match` | largest `\|<d, x>\| / \|\|d\|\|` | `dictionary (N, T)`, `table (N, P)` | `parameters`, `m0`, `match` | NumPy on the 100 mT dictionary |
| `mrf_match_svd` | the same in the leading subspace; `rank=` or `energy=` | as above | and `energy_kept` | NumPy SVD |

`t1_ir` has two signal models. Without `inversion_efficiency` it is `a + b exp(-TI/T1)`, three
parameters, for a scan whose efficiency or recovery is unknown; it needs 4 inversion times. With
`inversion_efficiency=eff` (`eff <= 1`) it is `M0 (1 - 2 eff exp(-TI/T1) + (2 eff - 1)
exp(-TR/T1))`, its magnitude for `data="magnitude"`, two parameters and at least 3 inversion times;
`tr` adds the last term and none drops it (`TR >> T1`). It is the steady state of an inversion
`Mz -> (1 - 2 eff) Mz`, a readout after `TI` that leaves no `Mz` (a 90 degree excitation or spin
echo with `TE << T1`) and recovery until the next inversion at `TR`; other readouts need another
form. Use it when the efficiency is known and the series is short or
never far past the null: there the third parameter of the free model is hardly determined. A wrong
`eff` or a missing `tr` biases T1 and nothing flags it. It returns the same maps, `a = M0 (1 +
exp(-TR/T1) (2 eff - 1))`, `b = -2 eff M0`. On the OSI2ONE phantom (7 inversion times, 50-500 ms)
the fixed model at `eff = 1` agrees with the shipped map to a median 0.11 ms, 90 % of the bright
voxels valid. That map is a dictionary match of the same model in steps of 0.45 ms (stored a quarter
turn from the images), and the step alone gives that difference: this is agreement with a reference
fit, not accuracy. With `eff = 0.95` the same data give T1 8 % higher.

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
In `unwrap_ls` and `b0_tikhonov`, a plane whose mask is empty also ends as `no_signal` with zero
outputs instead of being refused. `pc_background` refuses it: its mask is the static tissue, and
zero velocity would lose the flow of such a plane.

`mrf_match*` score `chunk` atoms at a time against 4096 voxels, so the device workspace grows with
the data, not the dictionary. `match` divides by the voxel's whole norm, so what compression loses
shows. An atom with under 1e-6 of its energy in the subspace never matches. Short fingerprints
compress poorly: check the parameter maps, not `energy_kept`, before using `mrf_match_svd`. The sign
of a field map is plus: phase grows as `+2 pi f t`.

`r2star_b0_lm` and `t1_vfa_lm` use one Levenberg-Marquardt engine (`fit/cpu_lm.rs`, `fit_lm.cu`); a
model is a start, a value with its Jacobian and the maps it reports. Each voxel is fitted at unit
peak and damped by `lambda diag(J^T J)`, `lambda` from 1e-3 (Nielsen's update), so no tolerance
depends on units. It stops on `gtol` (the largest cosine between the residual and a column of `J`) or
`xtol` (the step, both scaled by the columns of `J`).

`reason` is 0 for a valid voxel, 1 for a sample at most `eps` times the voxel's peak, 2 for a
parameter on a bound, 3 for a model that does not fit, 4 for two frequency aliases that fit alike and
5 for `max_iter` reached; `iterations` counts the trial steps, and the item's status is `max_iter`
if any voxel ran out. The `_var` maps, `|r|^2 / dof (J^T J)^-1` at the solution, are returned with
`variance=True` and are NaN without a degree of freedom (two flip angles). `r2star_min` and the lower
bound of R1 (`-1 / t1_max`) are below 0, so that noise about a slow decay is not cut off; a
flip-angle voxel with `r1 <= 0` has `t1` and `m0` infinite.

`r2star_b0_lm` starts from the phase steps of the closest echoes, so with uniform spacing `|f|` must
be below `alias_limit` (the fit wraps beyond it); it has no bipolar phase term. With unequal spacing
it also refits from `f +- k / step` and keeps the best. Its noise test is `|r|^2 / |y|^2` below the
quantile of `Beta(E - 2, 2)` at `significance` divided by the starts searched, so `significance` is an
upper bound on the share of pure-noise voxels that are valid. The flip-angle fits need
`|r| <= max_residual |y|`; they use magnitudes, so the noise floor biases them at low SNR, and with two
angles the line passes through both and nothing tests the model. `dti_wls` gives NaN in every map and
`valid = 0` where the tensor has a negative eigenvalue or a sample is at its floor, and `fa = 0` for a
zero tensor.

The IVIM and perfusion rows use the same engine. `ivim_*` needs four b-values below `b_split` and two
at or above it; a voxel with `f` on 0 has no `d_star` and is invalid, and the segmented `d` is biased
by what is left of the perfusion part at `b_split`. `tofts_*` fit concentration in the unit of `aif`
(no scaling), take real parts, accept zero samples, and need `E <= 128` uniform frames; `vp` may reach
`-vp_min`, so that noise about no plasma is not cut, while `ktrans = 0` (no uptake, `ve` undetermined)
is invalid. The convolution is a trapezoid on a uniform grid with no arterial delay, and the frame
time must resolve the arterial peak: against a finely integrated curve and a Parker input, `ktrans`
is within 0.6 % at 2 s frames, 3 % at 5 s and 15 % low at 10 s. `dsc_svd` returns `cbf = max r` in 1/s: multiply by the haematocrit and density constants
for ml/100g/min. A voxel is valid only with a bolus: the peak of its 3-frame mean must stand
`min_snr` (3) noise deviations above its median, the noise from the median second difference, so a
bolus weaker than that is rejected too. `tmax` below 0 means the voxel leads the arterial input.
Truncation underestimates `cbf` for short transit times: at the default threshold, 2 s frames and a
gamma-variate input of width 1.5 s it is 0.56, 0.73 and 0.83 of the truth at `mtt` 4, 8 and 12 s.
The circulant form needs curves back at baseline: with input and tissue both ending at 0.2 of their
peak `cbf` is 74 % low (10 % with `circulant=False`).

`valid_share` in `info` is the share of valid voxels of an item, for the engine fits, `amares`, the
basis fits and `dsc_svd`; an all-zero item has status `no_signal`.

`amares` reads a complex series `(..., N, H, W)`, `t = n dt` from the first sample. Each frequency
stays within `f_window` of its initial value and each linewidth below `linewidth_max`; a tie
`(source, ratio, delta)` makes a parameter `ratio * p[source] + delta`, for amplitude, frequency,
linewidth and phase in that order. Amplitudes are fitted with the other parameters, not eliminated
(no variable projection), and there is no HSVD start: the initial values are required. `crlb` is the
Cramer-Rao standard deviation from the residual's noise estimate: amplitude in input units, frequency
and linewidth in Hz, phase in rad. A voxel with one line on a bound is invalid as a whole.

`quest` (Ratiney 2005) and `spectrum_basis_fit` (the linear-combination approach of Provencher 1993)
fit the amounts of known metabolites, not lines: `basis` holds one simulated or measured free
induction decay per metabolite, with the sequence, echo time and field of the data and narrow lines.
A shift is within `shift_max` Hz of the basis, a broadening from 0 to `broadening_max` Hz is added
to its width, all lines get one phase, and an amount is in units of the basis signal, so the scale to
mmol/l (water reference, relaxation) is the caller's. The sign is `exp(+2 pi i f t)` with ppm growing
with `f`; conjugate the data and basis of the other convention. The start is a grid of common shifts
and broadenings, each a linear fit; the fit is the least-squares one with the noise variance estimated
along with it, by the bounded Levenberg-Marquardt steps of `fit/lcm/voxel.rs`. `crlb` is the
Cramer-Rao deviation of amount, shift (Hz) and broadening (Hz) of each metabolite, NaN for a shift or
broadening held at a bound; an amount of 0 has one too. A voxel is invalid when a signal of a quarter
of the strongest or more (at unit energy) is at a bound of shift or broadening, or
`|r| > max_residual |y|`; with `subtract_background` a first fit that fails makes it invalid too, with
the first fit's `reason`. A frequency far beyond `shift_max` ends on the lines of other metabolites.
In simulation that left 0.36 of the window's data or more, hence `max_residual=0.35` in
`spectrum_basis_fit`; raise it for data of which noise is a third, and look at `residual`.

`quest` has three ways to meet the broad background of macromolecules and lipids: leave out the first
`n_truncate` samples; add measured background signals to `basis`; or `subtract_background`, which
fits the metabolites to the later samples, models what is left of the first `background_points` by
`background_rank` damped exponentials (HSVD), subtracts that and fits all samples again. `crlb` does
not count the background's own uncertainty. `spectrum_basis_fit` fits its baseline along with the
rest: cubic B-splines at most `knot_spacing` apart, `baseline_smoothness` the weight of their squared
second differences. There the smoothness is an input, not chosen from the data, and there is no
line-shape kernel; the prior widths `shift_sd` and `broadening_sd` are about the metabolites' mean.
`phase_slope` turns about the middle of the window, not about `ppm_centre`. A line that its shift
takes out of the window is not seen: its amount can be anything, and its `crlb` is as large.
`crlb` counts penalty and priors as information, and exceeds the spread over noise where they matter.
Both are wrong for a line shape that is not the basis' times an exponential (eddy currents, poor
shim), for a metabolite missing from the basis, and for a small signal under a broad one: with
simulated macromolecule lines the five large metabolites came within six percent on average, but lactate at a
tenth of them, on a broad line at 1.4 ppm, was over four times the truth in `quest` without priors.

Neither row was compared with the program of its paper, and only simulated spectra (spin systems of
Govindaraju 2000, a hard pulse and acquisition) were used: there is no measured spectrum here. The
details of both papers' algorithms were not available in full; the rows follow the published signal
models, and the "Subtract" background as Cudalbu et al., C. R. Chimie 9:534 (2006) describe it.

On 32 x 32 voxels of 1024 samples with six signals, `quest` takes 63 ms on a P100 (0.30 s on eight
threads of its host, 2.0 s on one), 0.51 s with `subtract_background` (0.60 s, 3.5 s), and
`spectrum_basis_fit` 0.24 s (0.55 s, 3.6 s). The poles of the background are found on the host.

## Contrast preparation: ASL, magnetisation transfer, CEST, temperature

Rows of the voxelwise kind: a series `(..., E, H, W)` (coil images `(..., E, C, H, W)` for the
temperature), one value per pixel, NaN and `valid = 0` where it fails. The closed forms run as one
kernel per backend (`solvers/contrast`); `asl_buxton`, `wassr` and `cest_lorentzian` are models of
the Levenberg-Marquardt engine above.

| method | what | arrays, options | outputs |
|---|---|---|---|
| `asl_cbf` | single-delay CBF, pCASL/CASL and PASL (Alsop et al., Magn Reson Med 73:102, 2015) | `label (E,)` 1 control, -1 label; `m0 (H, W)`; `labelling`, `delay`, `tau`, `t1_blood`, `alpha`, `partition`, `m0_tr` | `cbf` ml/100g/min |
| `asl_buxton` | multi-delay CBF and arrival time (Buxton et al., Magn Reson Med 40:383, 1998) | `delay (E,)`, `m0`; as above, `t1_tissue` | `cbf`, `att` s |
| `mtr` | `100 (S0 - Smt) / S0` of `[S0, Smt]` | | `mtr` % |
| `mtsat` | MT saturation of PD, T1, MT images (Helms et al., Magn Reson Med 60:1396, 2008) | `flip_angle (3,)` deg, `tr (3,)` ms, `b1` optional | `mtsat` %, `r1` 1/s, `amplitude` |
| `wassr` | water line of a saturation shift referencing scan (Kim et al., Magn Reson Med 61:1441, 2009) | `offsets (E,)` ppm; `ref_ppm` | `shift`, `depth`, `width` |
| `cest_asym` | `Z(-d) - Z(+d)` shifted by the water line | `offsets`, `shift (H, W)` optional; `offset` | `mtr_asym`, `z_positive`, `z_negative` |
| `cest_lorentzian` | water, amide (+3.5 ppm) and NOE (-3.5 ppm) lines (Zaiss et al., J Magn Reson 211:149, 2011) | `offsets`; `amide_ppm`, `noe_ppm` | shift and three amplitudes and widths |
| `prf_temperature` | temperature from the proton resonance frequency shift (Ishihara et al., Magn Reson Med 34:814, 1995) | `te` ms, `b0` T, `alpha` ppm/degC | `temperature (E, H, W)` degC |

ASL: `delay` is the PLD (pCASL) or the TI (PASL), `tau` the label duration or QUIPSS II's `TI1`, both
in seconds; `alpha = 0` takes the consensus 0.85 or 0.98. `m0` is the proton density image of the
tissue; with `m0_tr` it is corrected for incomplete recovery with `t1_tissue`. `asl_cbf` checked
against the formula in float64 and against the CBF the patient twin's `asl_pair` put in (the same
model, so it checks the arithmetic, not the physiology). `asl_buxton` checked against the model
integrated as a convolution and against SciPy; it has one bolus, no dispersion, no exchange and no
arterial (macrovascular) signal, and its per-delay SNR on real data is low: read `att_var`.

`mtsat` inverts the small-angle signal equation exactly; on the Ernst equation at flip angles of 6
and 20 degrees it is within 3 % of the planted saturation. It has no `B1` correction of the MT
pulse itself, only of the flip angles.

CEST: images at `|offset| >= ref_ppm` (100) are the `S0` references. `cest_asym` interpolates
linearly, so sample densely around `d`. `cest_lorentzian` fits the water shift with the lines, so it
needs no WASSR map; a voxel without any pool signal leaves its width undetermined and can end on a
bound (invalid). The amplitudes of pools may be slightly negative (noise about no pool).

`prf_temperature` adds the coil-summed phase steps between successive frames (a step must stay
below pi) and gives the change against frame 0, with `alpha = -0.01` ppm/degC and phase growing as
`+2 pi f t`; change the sign of `alpha` if the scanner's phase grows the other way. Fat gives no
temperature. Drift of the field is removed afterwards by
`spectramr_io.thermometry.correct_drift(temperature, reference, order=1)`: the polynomial of
`pc_background`, fitted over unheated tissue.

None of these rows has been run on a real ASL, MT, CEST or thermometry scan: no such data is at hand.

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
Atoms that correlate with a voxel within float32 rounding of each other make the path depend on
rounding: one voxel's choice can turn a step's acceptance, after which the item's whole series
differs, between devices or with the data moved by 6e-8 (up to 7 % of the image on noisy data with
neighbouring `T1` atoms).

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
| `b1_bloch_siegert` | coil images `(..., 2, C, H, W)` with the off-resonant pulse at opposite offsets, `k_bs` (rad/G^2), `b1_nominal` (G), `noise_sigma` | `b1`, `b1_peak` (G), `phase` (rad), `valid` | Bloch simulation of a Fermi pulse, NumPy reference, qMRLab demo |

`b1_dam` is `alpha = arccos(s2 / (2 s1))` and needs `TR >> T1`, so `a <= 90` degrees. `b1_afi` is
`alpha = arccos((r n - 1) / (n - r))`, `r = s2 / s1`, `n = TR2 / TR1`, and needs `TR << T1`. Both
take the angle from magnitudes, so each has one branch: `b1_dam` up to 90 degrees, `b1_afi` up to
`arccos(-1/n)`, which also bounds its nominal `flip_angle`. Past it the second image changes sign and
the magnitude folds back (108 degrees reads as 72). With complex images that share their receive
phase this is seen: a voxel with `Re(conj(s1) s2) < -k noise_sigma sqrt(|s1|^2 + |s2|^2)`,
`k^2 = 2 ln(1 / significance)`, is not valid. **Magnitude images cannot be checked** (`needs_phase` is
`sign`): there a folded
angle is returned as valid. A voxel is `valid` when the arc cosine's argument is in range, that test
passes and
`s1^2 > 2 ln(1 / significance) noise_sigma^2`: a magnitude of pure complex Gaussian noise passes
that with chance `significance`. `noise_sigma` is the standard deviation of one real channel;
root-sum-of-squares images have a heavier noise tail, so more of their noise passes. Near
`alpha = 0` the arc cosine is ill-conditioned and noise pushes voxels out of range.

`b1_bloch_siegert` (Sacolick et al., 2010) reads the peak field from a phase: a pulse at offset `w
>> gamma B1` turns the spins by `k_bs B1_peak^2`, the pulse at `-w` by the opposite, and everything
the two images share drops out, so `phase = angle(sum_c s_0c conj(s_1c)) = 2 k_bs b1_peak^2`. `k_bs`
is the constant of **one** pulse, `gamma^2 / 2 * integral (B1(t) / B1_peak)^2 / w(t) dt` over its
envelope `B1(t)`, in rad/G^2 for `gamma` in rad/s/G and `w` in rad/s: compute it for the pulse of
the scan, it has no default. Image 0 is the one with the larger phase: the RF offset below the spins
when phase grows as `+2 pi f t`. In the wrong order the phase is negative and no voxel is valid,
except with `phase_max` near `2 pi`, where it reads as `2 pi - phase`: valid and wrong. The phase is
read over `(phase_max - 2 pi, phase_max]`, `phase_max` in `[pi, 2 pi]` (default `pi`), and a
negative one is not valid; **past 2 pi it wraps unseen**. A voxel is `valid` when both images are
above noise at `significance` and the phase lies `sqrt(2 ln(1 / significance))` of its standard
deviations inside `(0, 2 pi)`, which leaves out weak fields at low SNR; **where few voxels of a
region pass, they are those that read high** (0.03 G at an SNR of 10 and `k_bs` 74: 4 % valid at 1.5
times the field). The expansion in `B1^2 / w` costs under 0.5 % at 0.1 G and 4 kHz.

## MP2RAGE T1

`t1_mp2rage` takes the complex, coil-combined images of the two inversion times `(..., 2, H, W)`,
the sequence (`ti1`, `ti2`, `tr`, `tr_flash`, `flip1`, `flip2`, `shots_pre`, `shots_post`,
`efficiency` 0.96) and `noise_sigma`, and returns `t1` (ms), `uni` and `valid`. `uni` is
`Re(conj(s1) s2) / (|s1|^2 + |s2|^2)`; `t1` is read from the steady state's `uni(T1)` over
`[t1_min, t1_max]` (50 to 5000 ms), from its largest value down to the smallest after it. A voxel is
`valid` when `uni` lies strictly inside that branch and `|s1|^2 + |s2|^2 > 2 k noise_sigma^2`,
`exp(-k) (1 + k) = significance`. Magnitude images lose the sign of `uni` and give a wrong T1 that is
`valid`: `needs_phase` is `sign`. No B1 correction; `T2*` during the readout is not modelled. Proof:
a Bloch iteration of the sequence, planted T1 and the qMRLab demo.

The method can only return a T1 of that monotone branch, and a T1 outside it gives the `uni` of
another T1 inside it: that voxel is returned as `valid` and wrong. With one sequence of the tests a
true 60 ms reads as about 161 ms, and a T1 above 3686 ms reads shorter, **cerebrospinal fluid**
included. `info` holds `t1_branch_min` and `t1_branch_max` (ms); mask what you know to lie outside.
`info["valid_share"]` of `b1_dam`, `b1_afi`, `t1_mp2rage`, `despot2` and `irgnm_t1` is the share of valid voxels: their
status is `converged` even when no voxel is.

## DESPOT2 (T2)

`despot2` takes balanced SSFP magnitude images `(..., E, H, W)` at `flip_angle`s, `tr`, a `t1` map
(ms), optionally `b1`, and `noise_sigma`; it returns `t2` (ms), `m0`, `residual` and `valid`. With
`E1 = exp(-TR/T1)` the on-resonance steady state is a line, `S/sin a` against `S/tan a`, of slope
`(E1 - E2) / (1 - E1 E2)`, so T2 is one linear fit per voxel. The images must be free of banding
(on resonance, or combined over phase cycles); off resonance biases T2 and the fit does not show it.
`m0` includes the decay to the echo. `valid` needs a T2 in `[t2_min, t2_max]`, a relative residual
under `max_residual` (two angles leave none) and a series whose energy pure noise exceeds with
chance `significance`; a voxel with `T2 > T1` or `b1 * angle >= 180` degrees is not valid. The line
fit is biased low under noise (on magnitudes, a median T2 2 % low at SNR 14 and 7 % low at SNR 7,
SNR being the mean signal over the noise per channel) and an error of
the T1 map passes into T2 one for one. Proof: a Bloch iteration of the pulse train and NumPy's line fit.

## Phase-cycled bSSFP (T1, T2, M0, B0)

`bssfp_planet` (PLANET, Shcherbakova et al., 2018) takes complex, coil-combined balanced SSFP images
`(..., N, H, W)` at 6 or more different RF phase increments `phase_cycle=` (degrees, any spacing),
`tr`, `flip_angle`, `noise_sigma`, and optionally a `b1` map and `te`. It fits an ellipse to the
samples of a voxel in the complex plane and returns `t1`, `t2` (ms), `m0` (with `te` without the T2
decay), `b0` (Hz), `t1_sd`, `t2_sd`, `residual` and `valid`. The signal depends on `b0` only through
the phase `2 pi b0 TR` of one TR (their eqs. 1 to 3), so `b0` is known within
`alias_limit = 1 / (2 TR)`. The increment turns in the sense of `+2 pi f t`: increments counted in
the other sense fit no ellipse and leave no voxel valid, so negate them.

`t1_sd` and `t2_sd` are the standard deviations that `noise_sigma` leaves an efficient estimator (the
Cramer-Rao bound at the fitted values); the fit scatters by up to about twice as much. A voxel is
`valid` when the series and its change over the cycle exceed noise at `significance`, T1 and T2 lie
in their limits, `T2 <= 2 T1`, the model's residual is under `max_residual` (0.1) beyond noise and
both relative deviations are under `max_sd` (0.15).

**Where a tissue is near `max_sd`, the voxels that pass are those that read short**, because the
deviation is taken at the fitted values. Simulated share valid and median T1 over the truth, flip
angle 30 degrees, TR 8 ms, SNR per image:

| tissue, increments, SNR | `max_sd` 0.3 | `max_sd` 0.15 |
| --- | --- | --- |
| T1 1400, T2 100, 6, 20 | 24 %, 0.60 | 0 % |
| T1 1400, T2 100, 6, 50 | 99 %, 1.01 | 55 %, 0.88 |
| T1 1400, T2 100, 12, 50 | 100 %, 1.01 | 99 %, 1.01 |
| T1 1900, T2 250, 6, 100 | 99 %, 1.00 | 54 %, 0.88 |
| T1 4000, T2 1800, 6, 100 | 20 %, 0.30 | 3 %, 0.17 |
| T1 4000, T2 1800, 12, 100 | 17 %, 0.55 | 0.1 %, 0.31 |

So a map of a tissue of which only a part is valid is biased, and the few valid voxels of a fluid
are wrong; a fluid needs an SNR of several hundred and 12 increments.

It assumes one tissue per voxel, and **a small second pool passes as valid with a wrong T1**. In a
simulation of T1 830 ms with one fat peak 220 Hz away (SNR 100), a 5 % share of fat raises T1 by 17
to 21 % and 10 % by 23 to 27 %, at residuals of 2 to 6 % of the signal and with 71 to 100 % of the
voxels valid. At 20 %, 24 to 34 % are still valid, with T1 26 to 46 % too long; 30 % is rejected
from 8 increments on, and with 6 a tenth passes. A tighter `max_residual` would reject more fat and
most tissue with it: in one open in-vivo series (Zenodo record 13342533) the residual beyond noise
has a median of 11 %, and a `max_residual` of 0.1 keeps 41 % of the bright voxels (at a `max_sd` of
0.3). Myelin water leaves no usable trace: a pool of T1 1000, T2 15 ms at 20 % lowers T2 by 14 % at
a residual of 0.4 %. Below the Ernst angle the fit finds a wrong ellipse, which the residual
rejects.

Proof: a Bloch steady state by linear solves (Python) and by running the sequence (Rust), and
Fitzgibbon's eigenproblem by NumPy.

## Model-based T1 from k-space

`irgnm_t1` takes the k-space of a continuous low-flip-angle Look-Locker readout
`(..., T, C, H, W)`, `mask`, `maps` and `ti` (ms, one per frame) and returns `t1` (ms), `m0`, `mss`
and `valid`. It fits `S(TI) = mss - (mss + m0) exp(-TI r)` through `M F C` for the three maps at
once by the iteratively regularised Gauss-Newton method (`newton_steps` 12, `alpha0` 1, `q` 0.5,
inner CG to `cg_tol` 0.1), about the start `(0, 0, 1.5 / s)`, on data scaled so that the
zero-filled series has an rms of 0.5. `r` is real and held to `[0, 20] / s`; without the hold the
empty background of a fully sampled problem ran to a negative rate. `t1 = m0 / (mss r)`
(Deichmann & Haase), so it assumes their continuous readout, and a perfect inversion: at an efficiency
of 0.95 (`Mz -> -0.9 M0`) T1 reads 10 % low. Rates above 20 / s (`T1*` under 50 ms) are outside its range.

A voxel is `valid` when `T1` lies in `[t1_min, t1_max]` and its fitted energy
`sum_t ||C||^2 |S_t|^2` exceeds `margin ln(1 / significance) sigma^2 / f`, `sigma^2` the mean
squared residual of a measured element and `f` the measured share. `margin` (4) is empirical and
`significance` only nominal: the share of noise-only voxels that pass grows with undersampling and
fewer frames: 0.26 % at a quarter of the lines with 8 frames on the test coils, none at half
of them with 16. Undersampling also
aliases signal into the empty background: at a quarter of the lines and 8 frames up to 23 % of it
passed. No trajectory other than the Cartesian mask, no coil estimation and no spatial penalty.
Proof: planted maps and the same iteration in NumPy.

## Adding a method

The guide is the module page of `crates/spectramr_io/src/solvers/mod.rs`: which file each part goes
in, and the few files the lanes share.

`enlive` is `nlinv` with `sets` (2 or 3) image and map sets for data that one map per coil cannot
explain, returning `image (..., S, H, W)`, `maps (..., S, C, H, W)` and `coil_rss (..., H, W)`, the
sets' coil images added and then combined by root-sum-of-squares over coils, as BART's `nlinv -m`
returns it. The first image starts at
1 and the others at ramps along the columns and the rows, and each step makes every set's coils
orthogonal to the earlier ones. The split between the sets depends on those starts; it does not
follow rounding. Prefer
`nlinv` unless one map per coil visibly cannot explain the data. The fixed start is not free: on
single-map data the later sets keep part of the image (a 24 x 24 phantom at 9 steps: error 0.090,
`nlinv` 0.055; an M4Raw slice at R = 2: 0.080 against 0.081 at the default 8 steps, 0.133 against
0.080 at 11). No start amplitude from 0.01 to 1 removed this on the phantom. In a synthetic
fold-over it helped only when fully sampled, at 8 and 9 steps (0.017 against 0.019 to 0.023), and
was worse at R = 2.

`jsense` estimates the image and coil maps that are polynomials of total degree `poly_order` (5,
at most 8) in the pixel position, by `outer_iterations` alternations of a CG image step and one
ridge fit of all coils' coefficients. The first maps are the coil images of the central
`centre x centre` block, with their phase relative to the coil sum's: the object's phase stays in the
image, where the polynomials do not have to follow it. It returns `image` and `maps` as `nlinv` does.
Its NumPy check does not tell a `map_ridge` below about 1e-5 from the default 1e-7: at these sizes
the ridge then changes the image by less than float32 rounding allows for.

At the default `map_ridge`, a small problem with few centre lines is not reproducible across
devices: the data do not determine the maps where nothing is measured. A change of 6e-8 in the data
moves the host image by this much of its peak (5 coils, R = 2 with 8 centre lines):

| `map_ridge` | 64 x 48 | 56 x 40 |
|---|---|---|
| 1e-7 (the default) | 1.5e-2 | 0.9e-2 |
| 1e-2 | 9e-5 | 1.7e-4 |
| 1e-1 | 5e-6 | 4e-6 |

Raise `map_ridge` for such problems. On three M4Raw slices (R = 3, 20 centre lines) the default moves
by 1.8e-5.

## Noise amplification

`pseudo_replica(name, kspace, mask=mask, maps=maps)` reconstructs `replicas` (128) draws of
complex noise with any linear method and returns `noise`, the standard deviation per pixel, and the
g-factor `noise / (noise_full sqrt(R))` against the full mask (Robson, Magn Reson Med 60:895,
2008). `covariance (C, C)` colours the noise. With `n` replicas the estimates spread by about
`1 / (2 sqrt(n - 1))` for `noise` (`noise_spread`) and `1 / sqrt(2 n)` for `gfactor`
(`gfactor_spread`).
Samples off the grid get `noise` only: pass `weights=`, not `mask=`. The result is of the method as
called: `cg_sense` defaults to `mu = 0.01`, which lowers it (by about half on a 4-coil R = 2 case);
pass `mu=0` for SENSE's own g-factor.
