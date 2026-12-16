//! The kernel kinds' input lift and output domain (`_ensure_complex`, `match_input_domain`).
//!
//! - complex kernel: `y = op(complex(x))`; a real input gets `|y|` (torch's complex `abs`, hypot).
//! - magnitude kernel: `m = op(|x|)` (a real `x` as it is, sign included); a complex input gets
//!   `torch.polar(m, angle(x))` = `(m cos a, m sin a)`, `a = atan2(im, re)`; `(cos a, sin a)` is
//!   [`unit_phasor`]: `x / |x|` in float64 (within 1 ulp), the `atan2` chain for a zero or
//!   non-finite `x`.
//! - core kernel: in the input's dtype.
//! - gather kernel: as the complex kernel, reading `x` and writing `out` directly.
//!
//! A kernel that returns `Identity` leaves `x` as the answer, unlifted: the owner returned `x`.
//! One that returns `Computed` gets the canonical NaN written over its output ([`settle`]); a
//! real output is `|y|`, already canonical.
//! Peak memory: one complex (8 B/element) or float32 (4 B/element) copy for a lifted input.

use super::super::core::error::Result;
use super::super::kernels::math::canon::canonical_nan;
use super::super::kernels::math::elem::Elem;
use super::super::kernels::math::elementwise::{magnitude_threads, map_chunks, try_for_chunks};
use super::super::kernels::math::phasor::unit_phasor;
use super::{Applied, C32, Ctx, Data, DataMut};

/// `dst = src`, chunk-parallel.
fn copy<T: Copy + Send + Sync>(src: &[T], dst: &mut [T], threads: usize) -> Result<()> {
    map_chunks(src, dst, threads, |s, d| d.copy_from_slice(s))
}

/// `out`'s NaNs made canonical when the kernel computed every lane of it.
fn settle<T: Elem + Send>(a: Applied, out: &mut [T], threads: usize) -> Result<()> {
    if a != Applied::Computed {
        return Ok(());
    }
    try_for_chunks(out, threads, |_, piece| {
        canonical_nan(piece);
        Ok(())
    })
}

fn lift(x: &[f32], threads: usize) -> Result<Vec<C32>> {
    let mut z = vec![C32::new(0.0, 0.0); x.len()];
    map_chunks(x, &mut z, threads, |s, d| {
        for (o, &v) in d.iter_mut().zip(s) {
            *o = C32::new(v, 0.0);
        }
    })?;
    Ok(z)
}

pub(super) fn run_complex<F>(ctx: &Ctx, f: F, x: Data, out: DataMut) -> Result<()>
where
    F: Fn(&Ctx, &mut [C32]) -> Result<Applied>,
{
    let t = ctx.threads;
    match (x, out) {
        (Data::Complex(x), DataMut::Complex(out)) => {
            copy(x, out, t)?;
            match f(ctx, out)? {
                Applied::Identity => copy(x, out, t)?,
                a => settle(a, out, t)?,
            }
        }
        (Data::Real(x), DataMut::Real(out)) => {
            let mut work = lift(x, t)?;
            if f(ctx, &mut work)? == Applied::Identity {
                copy(x, out, t)?;
            } else {
                magnitude_threads(&work, out, t)?;
            }
        }
        _ => unreachable!("dtypes checked by apply"),
    }
    Ok(())
}

/// [`run_complex`] for a kernel that reads `x` and writes `out`: no copy of a complex `x`.
pub(super) fn run_gather<F>(ctx: &Ctx, f: F, x: Data, out: DataMut) -> Result<()>
where
    F: Fn(&Ctx, &[C32], &mut [C32]) -> Result<Applied>,
{
    let t = ctx.threads;
    match (x, out) {
        (Data::Complex(x), DataMut::Complex(out)) => match f(ctx, x, out)? {
            Applied::Identity => copy(x, out, t)?,
            a => settle(a, out, t)?,
        },
        (Data::Real(x), DataMut::Real(out)) => {
            let work = lift(x, t)?;
            let mut y = vec![C32::new(0.0, 0.0); x.len()];
            if f(ctx, &work, &mut y)? == Applied::Identity {
                copy(x, out, t)?;
            } else {
                magnitude_threads(&y, out, t)?;
            }
        }
        _ => unreachable!("dtypes checked by apply"),
    }
    Ok(())
}

pub(super) fn run_magnitude<F>(ctx: &Ctx, f: F, x: Data, out: DataMut) -> Result<()>
where
    F: Fn(&Ctx, &mut [f32]) -> Result<Applied>,
{
    let t = ctx.threads;
    match (x, out) {
        (Data::Complex(x), DataMut::Complex(out)) => {
            let mut mag = vec![0f32; x.len()];
            magnitude_threads(x, &mut mag, t)?;
            let a = f(ctx, &mut mag)?;
            if a == Applied::Identity {
                return copy(x, out, t);
            }
            try_for_chunks(out, t, |start, piece| {
                for ((o, z), &m) in piece.iter_mut().zip(&x[start..]).zip(&mag[start..]) {
                    let u = unit_phasor(*z);
                    *o = C32::new(m * u.re, m * u.im);
                }
                Ok(())
            })?;
            settle(a, out, t)
        }
        (Data::Real(x), DataMut::Real(out)) => {
            copy(x, out, t)?;
            match f(ctx, out)? {
                Applied::Identity => copy(x, out, t),
                a => settle(a, out, t),
            }
        }
        _ => unreachable!("dtypes checked by apply"),
    }
}

pub(super) fn run_core_gather<F>(ctx: &Ctx, f: F, x: Data, mut out: DataMut) -> Result<()>
where
    F: Fn(&Ctx, Data, DataMut) -> Result<Applied>,
{
    let a = f(ctx, x, out.reborrow())?;
    let t = ctx.threads;
    match (a, x, out) {
        (Applied::Identity, Data::Complex(x), DataMut::Complex(o)) => copy(x, o, t),
        (Applied::Identity, Data::Real(x), DataMut::Real(o)) => copy(x, o, t),
        (a, _, DataMut::Complex(o)) => settle(a, o, t),
        (a, _, DataMut::Real(o)) => settle(a, o, t),
    }
}

pub(super) fn run_core<F>(ctx: &Ctx, f: F, x: Data, mut out: DataMut) -> Result<()>
where
    F: Fn(&Ctx, DataMut) -> Result<()>,
{
    match (&x, &mut out) {
        (Data::Complex(x), DataMut::Complex(o)) => copy(x, o, ctx.threads)?,
        (Data::Real(x), DataMut::Real(o)) => copy(x, o, ctx.threads)?,
        _ => unreachable!("dtypes checked by apply"),
    }
    f(ctx, out)
}
