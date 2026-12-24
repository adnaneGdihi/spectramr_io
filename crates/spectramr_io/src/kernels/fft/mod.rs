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
//! - [`Conv::Plain`], NumPy's `np.fft.fft`/`ifft` (`norm="backward"`): no shift, the inverse
//!   scaled by `1/N` (the synthetic PDE generators, `kernels/synth/grf.rs`, `burgers.rs`).
//!
//! A multi-axis transform is the product of the 1-D ones; each axis pass is in `pass.rs`. The
//! normalisation is applied once, `1/sqrt(N)` or `1/N` with `N` the product of transformed
//! lengths, in the last pass. Equivalence to the torch owner: allclose (bound and measured error
//! in `native/README.md`); bitwise across thread counts (each unit runs the same code alone).
//!
//! Parallel over units (the sub-array from the first transformed axis on) with `scoped_par`;
//! one unit is computed inline. Peak memory: `out + threads * (T + S)` elements, with
//! `T = max over non-last axes of tile_width(n) * n` (about 32 KiB, at least 8 columns, so more on
//! axes longer than ~4096) and `S = max over axes of rustfft's in-place scratch`, measured as 0
//! (n = 17, 31), n (97, 256, 320) and 4.3 n (prime 4099).
//! Differences from the owner: complex128 stays complex128 (the owner casts to complex64), and
//! a real or real/imag-stacked input raises instead of being reinterpreted by `_to_complex`.
//! SIMD: rustfft's own run-time dispatch (AVX/SSE/scalar); the copies are plain loops.

use super::super::core::error::{Error, Result};
mod column;
mod intra;
pub mod lanes;
pub mod lines;
mod pass;
mod plan;
pub mod route;
#[cfg(test)]
mod tests;
#[cfg(test)]
mod tests_fft2c;
#[cfg(test)]
mod tests_ref;
#[cfg(test)]
mod tests_transpose;
mod transpose;
mod unit;

pub use plan::FftReal;
pub use unit::{Scratch, UnitPlan};

use super::super::core::{scoped_par, shape};
use num_complex::Complex;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Dir {
    Forward,
    Inverse,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Conv {
    Centred,
    TorchIo,
    Plain,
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

/// `fft2c` (`Forward`) or `ifft2c` of `(N, H, W, D)` data over `H` and `W`, in place: every
/// `(H, W)` plane, batched over the leading `N` and the trailing `D` without a permute. The one
/// centred 2-D owner of the library (degradations, project stages, scale kernels).
pub fn fft2c<T: FftReal>(
    buf: &mut [Complex<T>],
    (h, w, d): (usize, usize, usize),
    dir: Dir,
    t: usize,
) -> Result<()> {
    let n = buf.len() / (h * w * d).max(1);
    if d == 1 {
        return transform_threads(None, buf, &[n, h, w], &[1, 2], dir, Conv::Centred, t);
    }
    transform_threads(None, buf, &[n, h, w, d], &[1, 2], dir, Conv::Centred, t)
}

/// [`fft2c`] of `src` written into `dst` (same length): the first pass reads `src`, so a caller
/// that keeps its input makes no copy of it.
pub fn fft2c_into<T: FftReal>(
    src: &[Complex<T>],
    dst: &mut [Complex<T>],
    (h, w, d): (usize, usize, usize),
    dir: Dir,
    t: usize,
) -> Result<()> {
    let n = dst.len() / (h * w * d).max(1);
    if d == 1 {
        return transform_threads(Some(src), dst, &[n, h, w], &[1, 2], dir, Conv::Centred, t);
    }
    transform_threads(
        Some(src),
        dst,
        &[n, h, w, d],
        &[1, 2],
        dir,
        Conv::Centred,
        t,
    )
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
    if conv == Conv::Centred && route::to_mkl(shape, axes)? {
        return route::run_mkl(src, dst, &shape[axes[0]..], dir, threads);
    }
    let (a0, last) = (axes[0], axes[axes.len() - 1]);
    let inner: Vec<usize> = axes.iter().map(|&a| a - a0).collect();
    let lead: usize = shape[..a0].iter().product();
    let tail: usize = shape[last + 1..].iter().product();
    if column::wanted(lead, tail, std::mem::size_of_val(dst), threads) {
        let sub = &shape[a0..=last];
        return column::by_column(src, dst, sub, &inner, tail, dir, conv, threads);
    }
    let plan = UnitPlan::new(&shape[a0..], &inner, dir, conv);
    let unit_len = plan.len();
    if intra::wanted(lead, std::mem::size_of_val(dst), threads) {
        for (u, d) in dst.chunks_exact_mut(unit_len).enumerate() {
            let from = src.map(|x| &x[u * unit_len..(u + 1) * unit_len]);
            intra::unit_par(&plan, from, d, threads)?;
        }
        return Ok(());
    }
    scoped_par::try_for_each_run(dst, unit_len, threads, |first, run| {
        let mut s = plan.scratch();
        for (k, u) in run.chunks_exact_mut(unit_len).enumerate() {
            let from = src.map(|x| &x[(first + k) * unit_len..(first + k + 1) * unit_len]);
            plan.run(from, u, &mut s);
        }
        Ok(())
    })
}
