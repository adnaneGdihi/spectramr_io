# Diffusion beyond the tensor

`spectramr_io.diffusion`. One torch implementation on the device of the series (CPU or CUDA),
float64 inside. A series is `(E, *spatial)`; `bvals` in s/mm^2, `bvecs (E, 3)` unit vectors in the
axes the directions are wanted in. The diffusion tensor alone is `solvers.solve("dti_wls", ...)`.

## Kurtosis

`kurtosis(signal, bvals, bvecs)` fits `ln S = ln S0 - b D(n) + b^2/6 MD^2 W(n)` (Jensen et al.,
Magn Reson Med 53:1432, 2005) by weighted linear least squares, the weights the squared fitted
signal (Veraart et al., NeuroImage 81:335, 2013). It needs `b = 0`, two nonzero shells and 15
directions. `mk` is the mean of `K(n) = MD^2 W(n) / D(n)^2` over 512 directions, `rk` over the
circle across the principal eigenvector, `ak` along it. `fa`, `md`, `ad`, `rd` and `tensor` (order
xx yy zz xy xz yz, as `dti_wls`) come from the same fit.

Limits: no positivity constraint on `K`, no Rician bias correction, no outlier rejection. Noise at
high `b` biases `K`; a voxel with a non-positive-definite tensor or a floored sample is NaN.
Checked on the model's own signals and on two Gaussian pools against `3 var(D) / mean(D)^2`; not on
a real multi-shell scan.
