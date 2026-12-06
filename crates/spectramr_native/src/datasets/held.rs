//! The held dtype of a read array (`data/precision.py`, `_held_kspace`): a cast of a float or
//! complex array to the plan's dtype, and a trailing (re, im) axis joined into complex.
//!
//! Equivalence: bitwise against the owner's torch casts. Peak memory: the input plus one output.

use super::super::core::dtype::DType;
use super::super::core::error::{Error, Result};
use super::super::core::half::F16;
use super::super::sample::Array;
use super::super::sample::cast::{cast_complex, cast_real};
use super::super::sample::layout::join_pairs;
use super::super::sample::precision::PrecisionPlan;
use num_complex::Complex;

/// `a` cast to `to`: the same dtype is `a` itself; complex64 <-> complex128 and a float or integer
/// to float16/32/64 are torch's casts; any other pair raises naming both dtypes.
pub fn held(a: Array<'static>, to: DType) -> Result<Array<'static>> {
    let from = a.dtype();
    if from == to {
        return Ok(a);
    }
    let refused = || {
        Err(Error::Type(format!(
            "the dataset holds no {} array as {}",
            from.name(),
            to.name()
        )))
    };
    let shape = a.shape().to_vec();
    let mut out = Array::zeros_of(to, &shape)?;
    macro_rules! real {
        ($S:ty) => {
            match to {
                DType::F16 => cast_real(a.view::<$S>()?, out.view_mut::<F16>()?)?,
                DType::F32 => cast_real(a.view::<$S>()?, out.view_mut::<f32>()?)?,
                DType::F64 => cast_real(a.view::<$S>()?, out.view_mut::<f64>()?)?,
                _ => return refused(),
            }
        };
    }
    match (from, to) {
        (DType::C64, DType::C128) => {
            cast_complex::<f32, f64>(a.view::<Complex<f32>>()?, out.view_mut()?)?
        }
        (DType::C128, DType::C64) => {
            cast_complex::<f64, f32>(a.view::<Complex<f64>>()?, out.view_mut()?)?
        }
        (DType::F16, _) => real!(F16),
        (DType::F32, _) => real!(f32),
        (DType::F64, _) => real!(f64),
        (DType::U8, _) => real!(u8),
        (DType::I8, _) => real!(i8),
        (DType::I16, _) => real!(i16),
        (DType::U16, _) => real!(u16),
        (DType::I32, _) => real!(i32),
        (DType::U32, _) => real!(u32),
        (DType::I64, _) => real!(i64),
        (DType::U64, _) => real!(u64),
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
