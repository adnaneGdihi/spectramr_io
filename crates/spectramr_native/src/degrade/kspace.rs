//! k-space of 2-D planes, the one owner for the degrade kernels: the centred FFT pair over
//! `(H, W)` of every `(sample, coil)` plane (`fft2c` / `ifft2c`), and the per-line multiplier,
//! one factor per phase-encode line (a gain, a phase or a 0/1 line mask).
//!
//! The multiplier is torch's `k * m` for an `m` broadcast over the other axes: a real `m` as the
//! complex multiply by `(m, 0)` ([`mul_real`], so `0 * inf` is NaN and signed zeros are kept), a
//! complex one as the complex multiply. Peak memory: in place, plus the FFT's per-thread tiles.

use super::super::core::error::{Error, Result};
use super::super::core::scoped_par;
use super::super::kernels::fft::{Conv, Dir, transform_threads};
use super::super::kernels::math::elementwise::mul_real;
use super::C32;

/// The centred FFT (`dir`) of each `h x w` plane of `planes`.
pub(super) fn fft2c(
    planes: &mut [C32],
    h: usize,
    w: usize,
    dir: Dir,
    threads: usize,
) -> Result<()> {
    let n = planes.len() / (h * w).max(1);
    transform_threads(
        None,
        planes,
        &[n, h, w],
        &[1, 2],
        dir,
        Conv::Centred,
        threads,
    )
}

/// One factor per line: `lines` values shared by every sample, or `B * lines`, sample-major.
#[derive(Clone, Copy)]
pub(super) enum Mul<'a> {
    Real(&'a [f32]),
    Complex(&'a [C32]),
}

impl Mul<'_> {
    fn len(&self) -> usize {
        match self {
            Mul::Real(m) => m.len(),
            Mul::Complex(m) => m.len(),
        }
    }

    #[inline(always)]
    fn apply(&self, z: C32, i: usize) -> C32 {
        match self {
            Mul::Real(m) => mul_real(z, m[i]),
            Mul::Complex(m) => z * m[i],
        }
    }
}

/// `k[b, c, ky, kx] *= m[ky]`, `k` of `shape` `(B, C, H, W)`; one row of `W` per factor.
pub(super) fn scale_lines(k: &mut [C32], shape: [usize; 4], m: Mul, threads: usize) -> Result<()> {
    let [b, c, h, w] = shape;
    let per_sample = m.len() == b * h && b > 1;
    if m.len() != h && m.len() != b * h || k.len() != b * c * h * w {
        return Err(Error::Value(format!(
            "a multiplier of {} values for {h} lines of {b} samples, k-space of {}",
            m.len(),
            k.len()
        )));
    }
    if w == 0 || k.is_empty() {
        return Ok(());
    }
    scoped_par::try_for_each_run(k, w, threads, |first, run| -> Result<()> {
        for (j, row) in run.chunks_exact_mut(w).enumerate() {
            let r = first + j;
            let i = if per_sample { r / (c * h) * h } else { 0 } + r % h;
            row.iter_mut().for_each(|z| *z = m.apply(*z, i));
        }
        Ok(())
    })
}
