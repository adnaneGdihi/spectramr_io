//! The held dtype of a read array (`data/precision.py`, `_held_kspace`): a cast of a float or
//! complex array to the plan's dtype, and a trailing (re, im) axis joined into complex.
//!
//! Equivalence: bitwise against the owner's torch casts. Peak memory: the input plus one output.

use super::super::core::dtype::DType;
use super::super::core::error::Result;
use super::super::core::half::F16;
use super::super::sample::Array;
use super::super::sample::cast::{cast_complex, cast_real};
use super::super::sample::precision::PrecisionPlan;
use num_complex::Complex;

/// `a` cast to `to` (float or complex only; anything else is returned as it is).
pub fn held(a: Array<'static>, to: DType) -> Result<Array<'static>> {
    let from = a.dtype();
    if from == to {
        return Ok(a);
    }
    let shape = a.shape().to_vec();
    let mut out = Array::zeros_of(to, &shape)?;
    macro_rules! real {
        ($S:ty) => {
            match to {
                DType::F16 => cast_real(a.view::<$S>()?, out.view_mut::<F16>()?),
                DType::F32 => cast_real(a.view::<$S>()?, out.view_mut::<f32>()?),
                DType::F64 => cast_real(a.view::<$S>()?, out.view_mut::<f64>()?),
                _ => return Ok(a),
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
        (DType::F16, _) => real!(F16)?,
        (DType::F32, _) => real!(f32)?,
        (DType::F64, _) => real!(f64)?,
        _ => return Ok(a),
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
    Ok(match f {
        DType::F64 => {
            let v = a
                .view::<f64>()?
                .as_chunks::<2>()
                .0
                .iter()
                .map(|p| Complex::new(p[0], p[1]));
            Array::owned(&shape, v.collect())?
        }
        _ => {
            let v = a
                .view::<f32>()?
                .as_chunks::<2>()
                .0
                .iter()
                .map(|p| Complex::new(p[0], p[1]));
            Array::owned(&shape, v.collect())?
        }
    })
}
