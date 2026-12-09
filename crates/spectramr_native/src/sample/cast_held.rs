//! The held cast (`data/precision.py`): an array cast to the dtype a precision plan holds it in,
//! and `as_float`, the plan's float of real data. One owner for the sources (`datasets/held.rs`
//! re-exports it) and the coil stage at the head of the chain.
//!
//! Equivalence: bitwise against the owner's torch casts. Peak memory: the input plus one output.

use super::super::core::dtype::DType;
use super::super::core::error::{Error, Result};
use super::super::core::half::F16;
use super::Array;
use super::cast::{cast_complex, cast_real};
use super::precision::PrecisionPlan;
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

/// Real `a` held as the plan's `as_float` dtype; complex raises.
pub fn as_float(a: Array<'static>, plan: &PrecisionPlan) -> Result<Array<'static>> {
    let to = plan.as_float(a.dtype())?;
    held(a, to)
}
