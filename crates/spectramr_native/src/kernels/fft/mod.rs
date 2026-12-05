//! Centred FFTs over chosen axes of a C-contiguous complex array, batched over the leading axes.
//!
//! Conventions (per transformed axis of length `n`, `h = n / 2` floored):
//! - [`Conv::Centred`], the owner `infrastructure/physics/fft_ops.py` (`fft2c`, `ifft2c`, `fft1c`,
//!   `fftnc`): `fftshift(fft(ifftshift(x), norm="ortho"))`, the inverse with `ifft`. Closed form:
//!   `y[k] = n^-1/2 sum_j x[j] exp(-+2 pi i (k - h)(j - h) / n)`. Odd lengths included.
//! - [`Conv::TorchIo`], upstream `torchio.transforms.fourier.FourierTransform`: forward
//!   `fftshift(fftn(x))` unnormalised, inverse `ifftn(ifftshift(k))` scaled by `1/N`. Torchio
//!   transforms every axis it is given; over the last three axes this is torchio per channel.
//!   (spectraMR's `data/volumes/fourier.py` no longer runs this: it calls `fftnc`, i.e. `Centred`.)
//!
//! A multi-axis transform is the product of the 1-D ones; each axis pass is in `pass.rs`. The
//! normalisation is applied once, `1/sqrt(N)` or `1/N` with `N` the product of transformed
//! lengths, in the last pass. Equivalence to the torch owner: allclose (bound and measured error
//! in `native/README.md`); bitwise across thread counts (each unit runs the same code alone).
//!
//! Parallel over units (the sub-array from the first transformed axis on) with `scoped_par`;
//! one unit is computed inline. Peak memory: `out + threads * (T + S)` elements, with
//! `T = max over non-last axes of tile_width(n) * n` (about 128 KiB, at least 4 columns, so more on
//! axes longer than ~4096) and `S = max over axes of rustfft's in-place scratch`, measured as 0
//! (n = 17, 31), n (97, 256, 320) and 4.3 n (prime 4099).
//! Differences from the owner: complex128 stays complex128 (the owner casts to complex64), and
//! a real or real/imag-stacked input raises instead of being reinterpreted by `_to_complex`.
//! SIMD: rustfft's own run-time dispatch (AVX/SSE/scalar); the copies are plain loops.

use super::super::core::error::{Error, Result};
mod pass;
mod plan;
#[cfg(test)]
mod tests;
#[cfg(test)]
mod tests_ref;

pub use plan::FftReal;

use super::super::core::{scoped_par, shape};
use num_complex::Complex;
use pass::{Axis, tile_width};
use rustfft::FftDirection;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Dir {
    Forward,
    Inverse,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Conv {
    Centred,
    TorchIo,
}

/// The transform of `src` (shape `shape`) over `axes`, written into `dst`.
pub fn transform_into<T: FftReal>(
    src: &[Complex<T>],
    dst: &mut [Complex<T>],
    shape: &[usize],
    axes: &[usize],
    dir: Dir,
    conv: Conv,
) -> Result<()> {
    let t = scoped_par::threads()?;
    transform_threads(Some(src), dst, shape, axes, dir, conv, t)
}

/// The transform of `buf` over `axes`, in place.
pub fn transform_inplace<T: FftReal>(
    buf: &mut [Complex<T>],
    shape: &[usize],
    axes: &[usize],
    dir: Dir,
    conv: Conv,
) -> Result<()> {
    let t = scoped_par::threads()?;
    transform_threads(None, buf, shape, axes, dir, conv, t)
}

/// Checks `shape` against the buffers and `axes` (non-empty, strictly increasing, in range).
pub fn check(shape: &[usize], axes: &[usize], len: usize) -> Result<()> {
    let total = shape::count(shape)
        .ok_or_else(|| Error::Value(format!("shape {shape:?} overflows usize")))?;
    if total != len {
        return Err(Error::Value(format!(
            "shape {shape:?} holds {total} elements, buffer has {len}"
        )));
    }
    if axes.is_empty() || axes.windows(2).any(|w| w[0] >= w[1]) {
        return Err(Error::Value(format!(
            "axes {axes:?} must be non-empty and strictly increasing"
        )));
    }
    if axes[axes.len() - 1] >= shape.len() {
        return Err(Error::Value(format!(
            "axes {axes:?} out of range for {} dims",
            shape.len()
        )));
    }
    Ok(())
}

/// [`transform_into`] (`src` given) or [`transform_inplace`] on exactly `threads` threads.
pub fn transform_threads<T: FftReal>(
    src: Option<&[Complex<T>]>,
    dst: &mut [Complex<T>],
    shape: &[usize],
    axes: &[usize],
    dir: Dir,
    conv: Conv,
    threads: usize,
) -> Result<()> {
    check(shape, axes, dst.len())?;
    if let Some(s) = src
        && s.len() != dst.len()
    {
        return Err(Error::Value(format!(
            "input has {} elements, output {}",
            s.len(),
            dst.len()
        )));
    }
    if dst.is_empty() {
        return Ok(());
    }
    let a0 = axes[0];
    let unit_len: usize = shape[a0..].iter().product();
    let fdir = match dir {
        Dir::Forward => FftDirection::Forward,
        Dir::Inverse => FftDirection::Inverse,
    };
    // Last array axis first, so the copy from `src` fuses with the contiguous row pass.
    let plan: Vec<Axis<T>> = axes
        .iter()
        .rev()
        .map(|&a| {
            let n = shape[a];
            let (h, back) = (n / 2, (n - n / 2) % n);
            let (pre, post) = match (conv, dir) {
                (Conv::Centred, _) => (back, h),
                (Conv::TorchIo, Dir::Forward) => (0, h),
                (Conv::TorchIo, Dir::Inverse) => (back, 0),
            };
            Axis {
                n,
                outer: shape[a0..a].iter().product(),
                inner: shape[a + 1..].iter().product(),
                pre,
                post,
                fft: T::plan(n, fdir),
            }
        })
        .collect();
    let big_n: f64 = axes.iter().map(|&a| shape[a] as f64).product();
    let scale = match (conv, dir) {
        (Conv::Centred, _) => Some(T::of(1.0 / big_n.sqrt())),
        (Conv::TorchIo, Dir::Forward) => None,
        (Conv::TorchIo, Dir::Inverse) => Some(T::of(1.0 / big_n)),
    };
    let tile_len = plan
        .iter()
        .filter(|ax| ax.inner > 1)
        .map(|ax| tile_width::<T>(ax.n, ax.inner) * ax.n)
        .max()
        .unwrap_or(0);
    let fft_len = plan
        .iter()
        .map(|ax| ax.fft.get_inplace_scratch_len())
        .max()
        .unwrap_or(0);
    let zero = Complex::new(T::of(0.0), T::of(0.0));
    scoped_par::try_for_each_run(dst, unit_len, threads, |first, run| {
        let mut tile = vec![zero; tile_len];
        let mut fs = vec![zero; fft_len];
        for (k, u) in run.chunks_exact_mut(unit_len).enumerate() {
            let from = src.map(|s| &s[(first + k) * unit_len..(first + k + 1) * unit_len]);
            pass::unit(&plan, from, u, scale, &mut tile, &mut fs);
        }
        Ok(())
    })
}
