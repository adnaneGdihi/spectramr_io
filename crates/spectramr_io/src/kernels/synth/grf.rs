//! Gaussian random fields of the synthetic PDE datasets (`pde_synthetic.py`, `_grf_1d`, `_grf_2d`):
//! white noise filtered in Fourier space by `(1 + q)^(-(s + 1) / 2)` and normalised to zero mean
//! and unit population std. The noise is the caller's, in the compute dtype `T` (float32, or
//! float64 under `precision: double`); the PDE sources draw it (`datasets::pde_item::noise`).
//!
//! Arithmetic in the owner's order and dtypes (NumPy 2): the forward and inverse FFTs run in `T`
//! (`kernels/fft`, `Conv::Plain`), the filter in float64 (`1D: q = (k l)^2`, `2D: q = (kx^2 + ky^2)
//! l^2`, `pow` for the exponent), and the in-place `f *= spec` multiplies in complex128 and rounds
//! once to `T`. The mean and std are `kernels/math/reduce`'s (float64 accumulation) where NumPy
//! sums float32 pairwise in float32: the two differ by about one ulp of the mean.
//! Equivalence given the owner's noise: allclose, `|err| <= 2e-6` on the unit-variance field in
//! float32 (pocketfft and rustfft round differently, `native/tests/goldens/gen_pde_golden.py`).

use super::super::super::core::error::Result;
use super::super::fft::{Conv, Dir, FftReal, UnitPlan};
use super::super::math::Real;
use super::super::math::reduce::{Ddof, mean, std};
use num_complex::Complex;

/// `np.fft.fftfreq(n, d=1.0 / n)`: integer frequencies times `1 / (n d)` in float64.
pub fn fftfreq(n: usize) -> Vec<f64> {
    let val = 1.0 / (n as f64 * (1.0 / n as f64));
    let half = n.div_ceil(2);
    (0..n)
        .map(|i| (i as i64 - if i < half { 0 } else { n as i64 }) as f64 * val)
        .collect()
}

fn transform<T: FftReal>(buf: &mut [Complex<T>], shape: &[usize], dir: Dir) {
    let axes: Vec<usize> = (0..shape.len()).collect();
    let plan = UnitPlan::<T>::new(shape, &axes, dir, Conv::Plain);
    plan.run(None, buf, &mut plan.scratch());
}

/// The filtered, normalised field of `noise` (shape `shape`, one or two axes) under `spec`.
fn filtered<T: FftReal>(noise: &[T], shape: &[usize], spec: &[f64]) -> Result<Vec<T>> {
    let mut f: Vec<Complex<T>> = noise.iter().map(|&x| Complex::new(x, T::ZERO)).collect();
    transform(&mut f, shape, Dir::Forward);
    let at = <T as Real>::from_f64;
    for (z, &s) in f.iter_mut().zip(spec) {
        *z = Complex::new(at(z.re.to_f64() * s), at(z.im.to_f64() * s));
    }
    transform(&mut f, shape, Dir::Inverse);
    let field: Vec<T> = f.iter().map(|z| z.re).collect();
    let m = mean(&field, 1)?;
    let sd = std(&field, Ddof::Population, 1)? + at(1e-12);
    Ok(field.into_iter().map(|x| (x - m) / sd).collect())
}

/// `_grf_1d` of the owner's noise: `spec = (1 + (k l)^2)^(-(s + 1) / 2)`.
pub fn grf_1d<T: FftReal>(noise: &[T], length_scale: f64, smoothness: f64) -> Result<Vec<T>> {
    let e = -(smoothness + 1.0) / 2.0;
    let spec: Vec<f64> = fftfreq(noise.len())
        .iter()
        .map(|&k| {
            let q = k * length_scale;
            (1.0 + q * q).powf(e)
        })
        .collect();
    filtered(noise, &[noise.len()], &spec)
}

/// `_grf_2d` of the owner's `(n, n)` noise: `spec = (1 + (kx^2 + ky^2) l^2)^(-(s + 1) / 2)`.
pub fn grf_2d<T: FftReal>(
    noise: &[T],
    n: usize,
    length_scale: f64,
    smoothness: f64,
) -> Result<Vec<T>> {
    let (k, e, l2) = (
        fftfreq(n),
        -(smoothness + 1.0) / 2.0,
        length_scale * length_scale,
    );
    let mut spec = Vec::with_capacity(n * n);
    for &kx in &k {
        spec.extend(k.iter().map(|&ky| (1.0 + (kx * kx + ky * ky) * l2).powf(e)));
    }
    filtered(noise, &[n, n], &spec)
}
