//! k-space of 2-D planes, the one owner for the degrade kernels: the centred FFT pair over
//! `(H, W)` of every `(sample, coil)` plane (`fft2c` / `ifft2c`), and the multiplier, one factor
//! per phase-encode line ([`Per::Line`]: a gain, a phase, a 0/1 line mask) or per `(ky, kx)`
//! point ([`Per::Point`]: a window, a truncation, a readout filter).
//!
//! The multiplier is torch's `k * m` for an `m` broadcast over the other axes: a real `m` as the
//! complex multiply by `(m, 0)` ([`mul_real`], so `0 * inf` is NaN and signed zeros are kept), a
//! complex one as the complex multiply. Peak memory: in place, plus the FFT's per-thread tiles.

use super::super::core::error::{Error, Result};
use super::super::core::scoped_par;
use super::super::kernels::fft::{Conv, Dir, transform_threads};
use super::super::kernels::math::elementwise::mul_real;
use super::{Applied, C32, Ctx};

/// The centred FFT (`dir`) of each `h x w` plane of `planes`.
pub(super) fn fft2c(
    planes: &mut [C32],
    h: usize,
    w: usize,
    dir: Dir,
    threads: usize,
) -> Result<()> {
    fftc(planes, h, w, &[1, 2], dir, threads)
}

/// The centred FFT (`dir`) along `axes` of `[n, h, w]` planes: `[1, 2]` is `fft2c`, `[1]` the
/// phase-encode axis alone (the hybrid `(ky, x)` space).
pub(super) fn fftc(
    planes: &mut [C32],
    h: usize,
    w: usize,
    axes: &[usize],
    dir: Dir,
    threads: usize,
) -> Result<()> {
    let n = planes.len() / (h * w).max(1);
    transform_threads(None, planes, &[n, h, w], axes, dir, Conv::Centred, threads)
}

/// `(i - n // 2) / n` in float32 for `i < n`: cycles per pixel on a centred axis (DC at `n // 2`),
/// torch's `centred_freqs`.
pub(super) fn centred_freqs(n: usize) -> Vec<f32> {
    let (dc, nf) = ((n / 2) as f32, n as f32);
    (0..n).map(|i| (i as f32 - dc) / nf).collect()
}

/// The factors: `n` values shared by every sample, or `B * n`, sample-major (`n` per [`Per`]).
#[derive(Clone, Copy)]
pub(super) enum Mul<'a> {
    Real(&'a [f32]),
    Complex(&'a [C32]),
}

/// What one factor covers: a phase-encode line (`n = H`) or a `(ky, kx)` point (`n = H W`).
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Per {
    Line,
    Point,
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

/// `k[b, c, ky, kx] *= m[ky]` ([`Per::Line`]) or `m[ky, kx]` ([`Per::Point`]), `k` of `shape`
/// `(B, C, H, W)`, row-parallel.
pub(super) fn scale(
    k: &mut [C32],
    shape: [usize; 4],
    m: Mul,
    per: Per,
    threads: usize,
) -> Result<()> {
    let [b, c, h, w] = shape;
    let n = if per == Per::Line { h } else { h * w };
    let per_sample = m.len() == b * n && b > 1;
    if m.len() != n && m.len() != b * n || k.len() != b * c * h * w {
        return Err(Error::Value(format!(
            "a multiplier of {} values for {n} factors of {b} samples, k-space of {}",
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
            let line = if per_sample { r / (c * h) * h } else { 0 } + r % h;
            match per {
                Per::Line => row.iter_mut().for_each(|z| *z = m.apply(*z, line)),
                Per::Point => {
                    let at = line * w;
                    for (x, z) in row.iter_mut().enumerate() {
                        *z = m.apply(*z, at + x);
                    }
                }
            }
        }
        Ok(())
    })
}

/// The per-line readout phase ramp `exp(i phase(line, kx))` as a [`Per::Point`] table of
/// `lines x w` factors (`lines` = `H`, or `B H` sample-major), torch's `exp` of an imaginary
/// float32 phase: `(cos, sin)`. Built row-parallel; the multiply is [`scale`]'s.
pub(super) fn ramp(
    lines: usize,
    w: usize,
    phase: impl Fn(usize, usize) -> f32 + Sync,
    threads: usize,
) -> Result<Vec<C32>> {
    let mut t = vec![C32::new(0.0, 0.0); lines * w];
    if w == 0 {
        return Ok(t);
    }
    scoped_par::try_for_each_run(&mut t, w, threads, |first, run| -> Result<()> {
        for (j, row) in run.chunks_exact_mut(w).enumerate() {
            for (x, z) in row.iter_mut().enumerate() {
                let (s, c) = phase(first + j, x).sin_cos();
                *z = C32::new(c, s);
            }
        }
        Ok(())
    })?;
    Ok(t)
}

/// `fft2c`, the multiplier, `ifft2c`.
pub(super) fn through_kspace(ctx: &Ctx, buf: &mut [C32], m: Mul, per: Per) -> Result<Applied> {
    let [_, _, h, w] = ctx.shape;
    fft2c(buf, h, w, Dir::Forward, ctx.threads)?;
    scale(buf, ctx.shape, m, per, ctx.threads)?;
    fft2c(buf, h, w, Dir::Inverse, ctx.threads)?;
    Ok(Applied::Done)
}
