//! A `(C, H, W, D)` image as the `(C, D, H, W)` stack of in-plane planes `kernels::fft` runs one
//! unit per thread over, and back; `fft2c` / `ifft2c` of such a stack (centred, ortho, axes `H`
//! and `W`, as `infrastructure/physics/fft_ops.py`).

use super::super::super::core::error::Result;
use super::super::super::kernels::fft::{Conv, Dir, FftReal, transform_threads};
use super::super::super::kernels::math::Real;
use super::super::super::kernels::math::permute::permute_threads;
use num_complex::Complex;

/// `(C, H, W, D)` -> `(C, D, H, W)`.
pub fn to_planes<E: Copy + Default + Send + Sync>(
    x: &[E],
    sh: &[usize],
    t: usize,
) -> Result<Vec<E>> {
    let mut out = vec![E::default(); x.len()];
    if sh[3] == 1 {
        out.copy_from_slice(x);
    } else {
        permute_threads(x, sh, &[0, 3, 1, 2], &mut out, t)?;
    }
    Ok(out)
}

/// `(C, D, H, W)` -> `(C, H, W, D)`.
pub fn from_planes<E: Copy + Default + Send + Sync>(
    x: &[E],
    units: [usize; 4],
    t: usize,
) -> Result<Vec<E>> {
    let mut out = vec![E::default(); x.len()];
    if units[1] == 1 {
        out.copy_from_slice(x);
    } else {
        permute_threads(x, &units, &[0, 2, 3, 1], &mut out, t)?;
    }
    Ok(out)
}

/// `fft2c` (`forward`) or `ifft2c` of `(C, D, H, W)` planes, in place.
pub fn fft2c<T: Real + FftReal>(
    k: &mut [Complex<T>],
    units: [usize; 4],
    forward: bool,
    t: usize,
) -> Result<()> {
    let dir = if forward { Dir::Forward } else { Dir::Inverse };
    transform_threads(None, k, &units, &[2, 3], dir, Conv::Centred, t)
}
