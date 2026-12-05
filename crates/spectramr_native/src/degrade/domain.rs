//! The kernel kinds' input lift and output domain (`_ensure_complex`, `match_input_domain`).
//!
//! - complex kernel: `y = op(complex(x))`; a real input gets `|y|` (torch's complex `abs`, hypot).
//! - magnitude kernel: `m = op(|x|)` (a real `x` as it is, sign included); a complex input gets
//!   `torch.polar(m, angle(x))` = `(m cos a, m sin a)`, `a = atan2(im, re)`.
//! - core kernel: in the input's dtype.
//!
//! A kernel that returns `Identity` leaves `x` as the answer, unlifted: the owner returned `x`.
//! Peak memory: one complex (8 B/element) or float32 (4 B/element) copy for a lifted input.

use super::super::core::error::Result;
use super::super::kernels::math::elementwise::try_for_chunks;
use super::table::{ComplexOp, CoreOp, MagOp};
use super::{Applied, C32, Ctx, Data, DataMut};

fn lift(x: &[f32]) -> Vec<C32> {
    x.iter().map(|&v| C32::new(v, 0.0)).collect()
}

pub(super) fn run_complex(ctx: &Ctx, f: ComplexOp, x: Data, out: DataMut) -> Result<()> {
    match (x, out) {
        (Data::Complex(x), DataMut::Complex(out)) => {
            out.copy_from_slice(x);
            if f(ctx, out)? == Applied::Identity {
                out.copy_from_slice(x);
            }
        }
        (Data::Real(x), DataMut::Real(out)) => {
            let mut work = lift(x);
            if f(ctx, &mut work)? == Applied::Identity {
                out.copy_from_slice(x);
            } else {
                try_for_chunks(out, ctx.threads, |start, piece| {
                    for (o, z) in piece.iter_mut().zip(&work[start..]) {
                        *o = z.re.hypot(z.im);
                    }
                    Ok(())
                })?;
            }
        }
        _ => unreachable!("dtypes checked by apply"),
    }
    Ok(())
}

pub(super) fn run_magnitude(ctx: &Ctx, f: MagOp, x: Data, out: DataMut) -> Result<()> {
    match (x, out) {
        (Data::Complex(x), DataMut::Complex(out)) => {
            let mut mag: Vec<f32> = x.iter().map(|z| z.re.hypot(z.im)).collect();
            if f(ctx, &mut mag)? == Applied::Identity {
                out.copy_from_slice(x);
                return Ok(());
            }
            try_for_chunks(out, ctx.threads, |start, piece| {
                for ((o, z), &m) in piece.iter_mut().zip(&x[start..]).zip(&mag[start..]) {
                    let a = z.im.atan2(z.re);
                    *o = C32::new(m * a.cos(), m * a.sin());
                }
                Ok(())
            })
        }
        (Data::Real(x), DataMut::Real(out)) => {
            out.copy_from_slice(x);
            if f(ctx, out)? == Applied::Identity {
                out.copy_from_slice(x);
            }
            Ok(())
        }
        _ => unreachable!("dtypes checked by apply"),
    }
}

pub(super) fn run_core(ctx: &Ctx, f: CoreOp, x: Data, mut out: DataMut) -> Result<()> {
    match (&x, &mut out) {
        (Data::Complex(x), DataMut::Complex(o)) => o.copy_from_slice(x),
        (Data::Real(x), DataMut::Real(o)) => o.copy_from_slice(x),
        _ => unreachable!("dtypes checked by apply"),
    }
    f(ctx, out).map(|_| ())
}

/// `z * complex(r, 0)` as torch's complex multiply: `(a r - b 0, a 0 + b r)`, so an infinite
/// part turns the other into NaN exactly as the owner's does.
#[inline]
pub fn mul_real(z: C32, r: f32) -> C32 {
    C32::new(z.re * r - z.im * 0.0, z.re * 0.0 + z.im * r)
}
