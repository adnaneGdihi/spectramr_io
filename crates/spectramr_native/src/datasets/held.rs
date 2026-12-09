//! The held dtype of a read array (`data/precision.py`, `_held_kspace`): the cast of a float or
//! complex array to the plan's dtype (`sample::cast_held`, re-exported), and a trailing (re, im)
//! axis joined into complex.
//!
//! `held_permuted` is `held` then a permutation in one pass over memory (`permute_map_threads`).
//! Tests: `tests_held.rs`.
//!
//! Equivalence: bitwise against the owner's torch casts. Peak memory: the input plus one output.

use super::super::core::dtype::DType;
use super::super::core::error::{Error, Result};
use super::super::core::half::F16;
use super::super::core::shape::permuted_shape;
use super::super::kernels::math::permute::permute_map_threads;
use super::super::sample::cast::{FromFloat, ToFloat};
use super::super::sample::layout::join_pairs;
use super::super::sample::precision::PrecisionPlan;
use super::super::sample::{Array, PlaneElem};
use num_complex::Complex;

pub use super::super::sample::cast_held::{as_float, held};

/// Whether every value of `d` is a value of `via`, so a cast through `via` first changes nothing.
fn exact_in(d: DType, via: DType) -> bool {
    match via {
        DType::F32 => matches!(
            d,
            DType::U8 | DType::I8 | DType::I16 | DType::U16 | DType::F16 | DType::F32
        ),
        DType::F64 => !matches!(d, DType::I64 | DType::U64) && !d.is_complex(),
        _ => d == via,
    }
}

/// `held(held(a, via), to).permute(perm)` contiguous (`via`: the owner's cast before `as_float`,
/// e.g. `.to(float32)` or `get_fdata`'s float64), in one cast-and-permute pass where one cast gives
/// the same bytes, on one thread (an item's kernels take a literal 1). A dtype pair `held` does
/// not cast raises.
pub fn held_permuted(
    a: Array<'static>,
    via: Option<DType>,
    to: DType,
    perm: &[usize],
) -> Result<Array<'static>> {
    let a = match via {
        Some(v) if v != to && !exact_in(a.dtype(), v) => held(a, v)?,
        _ => a,
    };
    if a.dtype() == to && perm.iter().enumerate().all(|(i, &p)| i == p) {
        return Ok(a);
    }
    let shape = permuted_shape(a.shape(), perm)?;
    let threads = 1;
    let mut out = Array::zeros_of(to, &shape)?;
    fn go<S: ToFloat + PlaneElem, D: FromFloat + PlaneElem>(
        a: &Array<'_>,
        perm: &[usize],
        out: &mut Array<'static>,
        t: usize,
    ) -> Result<()> {
        permute_map_threads(
            a.view::<S>()?,
            a.shape(),
            perm,
            out.view_mut::<D>()?,
            D::cast,
            t,
        )
    }
    let refused = || {
        Err(Error::Type(format!(
            "the dataset holds no {} array as {}",
            a.dtype().name(),
            to.name()
        )))
    };
    macro_rules! real {
        ($S:ty) => {
            match to {
                DType::F16 => go::<$S, F16>(&a, perm, &mut out, threads)?,
                DType::F32 => go::<$S, f32>(&a, perm, &mut out, threads)?,
                DType::F64 => go::<$S, f64>(&a, perm, &mut out, threads)?,
                _ => return refused(),
            }
        };
    }
    match a.dtype() {
        DType::F16 => real!(F16),
        DType::F32 => real!(f32),
        DType::F64 => real!(f64),
        DType::U8 => real!(u8),
        DType::I8 => real!(i8),
        DType::I16 => real!(i16),
        DType::U16 => real!(u16),
        DType::I32 => real!(i32),
        DType::U32 => real!(u32),
        DType::I64 => real!(i64),
        DType::U64 => real!(u64),
        _ => return refused(),
    }
    Ok(out)
}

/// `_held_kspace`: complex held, a trailing pair joined, other floats held.
pub fn held_kspace(a: Array<'static>, plan: &PrecisionPlan) -> Result<Array<'static>> {
    let dt = a.dtype();
    if dt.is_complex() {
        return held(a, plan.target(dt));
    }
    if a.shape().last() != Some(&2) {
        return held(a, plan.target(dt));
    }
    let f = match plan.as_float(dt)? {
        DType::F16 => DType::F32,
        f => f,
    };
    let shape = a.shape()[..a.ndim() - 1].to_vec();
    let a = held(a, f)?;
    // An interleaved (re, im) pair is `join_pairs` with a plane of one element.
    Ok(match f {
        DType::F64 => {
            let src = a.view::<f64>()?;
            let mut out = vec![Complex::new(0.0, 0.0); src.len() / 2];
            join_pairs(src, 1, &mut out, |v| v);
            Array::owned(&shape, out)?
        }
        _ => {
            let src = a.view::<f32>()?;
            let mut out = vec![Complex::new(0.0f32, 0.0); src.len() / 2];
            join_pairs(src, 1, &mut out, |v| v);
            Array::owned(&shape, out)?
        }
    })
}

#[cfg(test)]
#[path = "tests_held.rs"]
mod tests;
