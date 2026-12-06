//! k-space of 2-D planes, the one owner for the degrade kernels: the centred FFT pair over
//! `(H, W)` of every `(sample, coil)` plane (`fft2c` / `ifft2c`), and the multiplier, one factor
//! per phase-encode line ([`Per::Line`]: a gain, a phase, a 0/1 line mask) or per `(ky, kx)`
//! point ([`Per::Point`]: a window, a truncation, a readout filter).
//!
//! The multiplier is torch's `k * m` for an `m` broadcast over the other axes: a real `m` as the
//! complex multiply by `(m, 0)` ([`mul_real`], so `0 * inf` is NaN and signed zeros are kept), a
//! complex one as the complex multiply.
//!
//! Drivers: [`planes`] runs a body on each plane (optionally a subset) between its forward and
//! inverse transforms, all three inside one worker per run of planes, so a plane stays in cache;
//! [`in_kspace`] is its forward-body-inverse form and [`through_kspace`] the multiplier through
//! it. The plans are made once on the calling thread. [`table`] and [`grid`] are the row-parallel
//! shapes for tables and image-domain passes. Each plane's or row's work depends on its index
//! only, so the result does not depend on the thread count; below `scoped_par::PAR_MIN_BYTES` a
//! driver runs inline. Peak memory: in place, plus one FFT scratch and one [`Tmp`] per thread.

use super::super::core::error::{Error, Result};
use super::super::core::scoped_par;
use super::super::kernels::fft::{Conv, Dir, UnitPlan, transform_threads};
use super::super::kernels::math::Real;
use super::super::kernels::math::elementwise::{mul_field_threads, mul_real};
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

/// `exp(i phi)` as torch's `exp` of an imaginary float32: `(cos, sin)`.
#[inline]
pub(super) fn cis(phi: f32) -> C32 {
    let (s, c) = phi.sin_cos();
    C32::new(c, s)
}

/// `|z|`, torch's complex64 `abs` (glibc `hypotf`, bit for bit).
#[inline]
pub(super) fn abs(z: C32) -> f32 {
    <f32 as Real>::hypot(z.re, z.im)
}

/// `2 centred_freqs(n)`, the `[-1, 1)` grid.
pub(super) fn unit_freqs(n: usize) -> Vec<f32> {
    centred_freqs(n).iter().map(|f| 2.0 * f).collect()
}

/// `buf` times a per-sample `H x W` real field whose row `s H + y` is `fill(s H + y, row)`. With
/// at least as many samples as threads each worker builds one sample's field at a time in its own
/// scratch (it stays in cache for the sample's coils); else one [`table`], then one multiply.
pub(super) fn field_mul(
    ctx: &Ctx,
    buf: &mut [C32],
    fill: impl Fn(usize, &mut [f32]) + Sync,
) -> Result<()> {
    let [b, c, h, w] = ctx.shape;
    let (hw, n) = (h * w, c * h * w);
    if buf.is_empty() {
        return Ok(());
    }
    if b < ctx.threads.max(1) {
        let f = table(b * h, w, ctx.threads, fill)?;
        return mul_field_threads(None, &f, hw, buf, ctx.threads);
    }
    scoped_par::try_for_each_run(buf, n, ctx.threads, |first, run| -> Result<()> {
        let mut f = vec![0f32; hw];
        for (k, sample) in run.chunks_exact_mut(n).enumerate() {
            let s = first + k;
            for (y, row) in f.chunks_exact_mut(w).enumerate() {
                fill(s * h + y, row);
            }
            mul_field_threads(None, &f, hw, sample, 1)?;
        }
        Ok(())
    })
}

/// Elements from which a table's build runs on threads: it is libm-bound, not memory-bound.
const TABLE_PAR_MIN: usize = 1 << 14;

/// The `lines x w` table, each row filled by `fill(line, row)`, row-parallel.
pub(super) fn table<T: Copy + Default + Send>(
    lines: usize,
    w: usize,
    threads: usize,
    fill: impl Fn(usize, &mut [T]) + Sync,
) -> Result<Vec<T>> {
    let mut t = vec![T::default(); lines * w];
    if w == 0 || t.is_empty() {
        return Ok(t);
    }
    let threads = if t.len() < TABLE_PAR_MIN { 1 } else { threads };
    scoped_par::try_for_each_run(&mut t, w, threads, |first, run| -> Result<()> {
        for (j, row) in run.chunks_exact_mut(w).enumerate() {
            fill(first + j, row);
        }
        Ok(())
    })?;
    Ok(t)
}

/// The `lines x w` table `f(line, x)`, row-parallel.
pub(super) fn grid<T: Copy + Default + Send>(
    lines: usize,
    w: usize,
    threads: usize,
    f: impl Fn(usize, usize) -> T + Sync,
) -> Result<Vec<T>> {
    table(lines, w, threads, |y, row| {
        for (x, v) in row.iter_mut().enumerate() {
            *v = f(y, x);
        }
    })
}

/// The factors: `n` values shared by every sample, or `B * n`, sample-major (`n` per [`Per`]).
#[derive(Clone, Copy)]
pub(super) enum Mul<'a> {
    Real(&'a [f32]),
    Complex(&'a [C32]),
}

/// What one factor covers: a phase-encode line (`n = H`), a `(ky, kx)` point (`n = H W`) or a
/// readout column (`n = W`).
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Per {
    Line,
    Point,
    Column,
}

impl Per {
    fn count(self, h: usize, w: usize) -> usize {
        match self {
            Per::Line => h,
            Per::Point => h * w,
            Per::Column => w,
        }
    }
}

impl Mul<'_> {
    fn len(&self) -> usize {
        match self {
            Mul::Real(m) => m.len(),
            Mul::Complex(m) => m.len(),
        }
    }

    /// Every factor is exactly one (`(1, ±0)` for a complex one).
    fn all_one(&self) -> bool {
        match self {
            Mul::Real(m) => m.iter().all(|&v| v == 1.0),
            Mul::Complex(m) => m.iter().all(|v| v.re == 1.0 && v.im == 0.0),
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

/// Whether the factors are per sample, after checking their count against `shape`.
fn per_sample(shape: [usize; 4], m: Mul, per: Per, len: usize) -> Result<bool> {
    let [b, c, h, w] = shape;
    let n = per.count(h, w);
    if m.len() != n && m.len() != b * n || len != b * c * h * w {
        return Err(Error::Value(format!(
            "a multiplier of {} values for {n} factors of {b} samples, k-space of {len}",
            m.len(),
        )));
    }
    Ok(m.len() == b * n && b > 1)
}

/// The multiplier on `run`, whole rows of k-space from row `first` on.
fn scale_rows(run: &mut [C32], first: usize, shape: [usize; 4], m: Mul, per: Per, ps: bool) {
    let [_, c, h, w] = shape;
    for (j, row) in run.chunks_exact_mut(w).enumerate() {
        let r = first + j;
        let line = if ps { r / (c * h) * h } else { 0 } + r % h;
        let at = match per {
            Per::Line => {
                row.iter_mut().for_each(|z| *z = m.apply(*z, line));
                continue;
            }
            Per::Point => line * w,
            Per::Column => {
                if ps {
                    r / (c * h) * w
                } else {
                    0
                }
            }
        };
        for (x, z) in row.iter_mut().enumerate() {
            *z = m.apply(*z, at + x);
        }
    }
}

/// `k[b, c, ky, kx] *= m[ky]` ([`Per::Line`]), `m[ky, kx]` ([`Per::Point`]) or `m[kx]`
/// ([`Per::Column`]), `k` of `shape`
/// `(B, C, H, W)`, row-parallel.
pub(super) fn scale(
    k: &mut [C32],
    shape: [usize; 4],
    m: Mul,
    per: Per,
    threads: usize,
) -> Result<()> {
    let ps = per_sample(shape, m, per, k.len())?;
    let w = shape[3];
    if w == 0 || k.is_empty() {
        return Ok(());
    }
    scoped_par::try_for_each_run(k, w, threads, |first, run| -> Result<()> {
        scale_rows(run, first, shape, m, per, ps);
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
    grid(lines, w, threads, |y, x| cis(phase(y, x)))
}

/// What [`planes`] does around its body: forward then inverse, only the inverse (the planes are
/// already in k-space), or no transform (an image-domain pass).
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Steps {
    Pair,
    Inverse,
    Image,
}

/// Per-thread scratch a body may size as it needs.
#[derive(Default)]
pub(super) struct Tmp {
    pub c: Vec<C32>,
    pub f: Vec<f32>,
    pub g: Vec<f32>,
}

/// `body(p, plane)` on every plane `p` (or those `select` marks) of `buf`, between the centred
/// FFTs along `axes` (`[1, 2]` or `[1]`, as [`fftc`]) that `steps` asks for.
pub(super) fn planes(
    ctx: &Ctx,
    buf: &mut [C32],
    axes: &[usize],
    select: Option<&[bool]>,
    steps: Steps,
    body: impl Fn(usize, &mut [C32], &mut Tmp) -> Result<()> + Sync,
) -> Result<()> {
    let [_, _, h, w] = ctx.shape;
    let n = h * w;
    if n == 0 || buf.is_empty() {
        return Ok(());
    }
    let unit: Vec<usize> = axes.iter().map(|a| a - 1).collect();
    let plans = (steps != Steps::Image).then(|| {
        (
            UnitPlan::<f32>::new(&[h, w], &unit, Dir::Forward, Conv::Centred),
            UnitPlan::<f32>::new(&[h, w], &unit, Dir::Inverse, Conv::Centred),
        )
    });
    let mut work: Vec<(usize, &mut [C32])> = buf
        .chunks_exact_mut(n)
        .enumerate()
        .filter(|(p, _)| select.is_none_or(|s| s[*p]))
        .collect();
    let t = scoped_par::threads_for(work.len() * n * size_of::<C32>(), ctx.threads);
    scoped_par::try_for_each_run(&mut work, 1, t, |_, run| -> Result<()> {
        let mut s = plans.as_ref().map(|(f, i)| (f.scratch(), i.scratch()));
        let mut tmp = Tmp::default();
        for (p, plane) in run.iter_mut() {
            if let (Some((f, _)), Some((sf, _)), Steps::Pair) = (&plans, &mut s, steps) {
                f.run(None, plane, sf);
            }
            body(*p, plane, &mut tmp)?;
            if let (Some((_, i)), Some((_, si))) = (&plans, &mut s) {
                i.run(None, plane, si);
            }
        }
        Ok(())
    })
}

/// `body` between `fft2c` and `ifft2c` of every plane (`select`: only the marked ones).
pub(super) fn in_kspace(
    ctx: &Ctx,
    buf: &mut [C32],
    axes: &[usize],
    select: Option<&[bool]>,
    body: impl Fn(usize, &mut [C32], &mut Tmp) -> Result<()> + Sync,
) -> Result<()> {
    planes(ctx, buf, axes, select, Steps::Pair, body)
}

/// The multiplier of plane `p` (a [`planes`] body).
pub(super) fn scale_plane(ctx: &Ctx, plane: &mut [C32], p: usize, m: Mul, per: Per) {
    let [b, _, h, w] = ctx.shape;
    let ps = m.len() == b * per.count(h, w) && b > 1;
    scale_rows(plane, p * ctx.shape[2], ctx.shape, m, per, ps);
}

/// `fft2c`, the multiplier, `ifft2c`, per plane.
pub(super) fn through_kspace(ctx: &Ctx, buf: &mut [C32], m: Mul, per: Per) -> Result<Applied> {
    per_sample(ctx.shape, m, per, buf.len())?;
    in_kspace(ctx, buf, &[1, 2], None, |p, plane, _| {
        scale_plane(ctx, plane, p, m, per);
        Ok(())
    })?;
    Ok(Applied::Done)
}

/// [`through_kspace`], except that a multiplier of exactly one everywhere leaves `buf` as it is.
pub(super) fn through_kspace_unless_one(
    ctx: &Ctx,
    buf: &mut [C32],
    m: Mul,
    per: Per,
) -> Result<Applied> {
    if m.all_one() {
        return Ok(Applied::Done);
    }
    through_kspace(ctx, buf, m, per)
}
