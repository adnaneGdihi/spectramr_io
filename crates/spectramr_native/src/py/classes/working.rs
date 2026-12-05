//! The float an intensity operation computes in: torch's `.float()` promotion of the stored
//! dtype, as one Rust pass over the voxels instead of a Python tensor copy.
//!
//! float32 is read in place; float64 is read in place where the owner keeps it (bias field,
//! noise) and rounded to float32 where it calls `.float()` (z-normalisation, gamma); every other
//! real dtype torch can `.float()` is cast to float32 with torch's conversion
//! (`sample::cast::ToFloat`; bfloat16 by widening its bits). Complex data is refused by name.

use super::super::super::core::dtype::{BoolByte, DType};
use super::super::super::core::error::Result;
use super::super::super::core::half::F16;
use super::super::super::core::limits::try_zeroed;
use super::super::super::core::reader::{Sample, cast};
use super::super::super::sample::cast::{ToFloat, cast_real};
use super::super::plane::{err, torch_dtype};
use pyo3::exceptions::PyTypeError;
use pyo3::prelude::*;
use std::borrow::Cow;

pub enum Work<'a> {
    F32(Cow<'a, [f32]>),
    F64(&'a [f64]),
}

fn all<T: Sample>(b: &[u8]) -> Result<&[T]> {
    cast(b, b.len() / std::mem::size_of::<T>())
}

fn up<S: Sample + ToFloat>(b: &[u8]) -> Result<Cow<'static, [f32]>> {
    let s = all::<S>(b)?;
    let mut v = try_zeroed::<f32>(s.len(), "the float32 promotion")?;
    cast_real(s, &mut v)?;
    Ok(Cow::Owned(v))
}

/// The voxels `bytes` of torch dtype `name` as the float the operation computes in.
pub fn working<'a>(name: &str, bytes: &'a [u8], keep_f64: bool) -> PyResult<Work<'a>> {
    let w = match torch_dtype(name) {
        Some(DType::F32) => Work::F32(Cow::Borrowed(all::<f32>(bytes).map_err(err)?)),
        Some(DType::F64) if keep_f64 => Work::F64(all::<f64>(bytes).map_err(err)?),
        Some(DType::F64) => Work::F32(up::<f64>(bytes).map_err(err)?),
        Some(DType::F16) => Work::F32(up::<F16>(bytes).map_err(err)?),
        Some(DType::Bool) => Work::F32(up::<BoolByte>(bytes).map_err(err)?),
        Some(DType::U8) => Work::F32(up::<u8>(bytes).map_err(err)?),
        Some(DType::I8) => Work::F32(up::<i8>(bytes).map_err(err)?),
        Some(DType::I16) => Work::F32(up::<i16>(bytes).map_err(err)?),
        Some(DType::I32) => Work::F32(up::<i32>(bytes).map_err(err)?),
        Some(DType::U16) => Work::F32(up::<u16>(bytes).map_err(err)?),
        Some(DType::U32) => Work::F32(up::<u32>(bytes).map_err(err)?),
        Some(DType::I64) => Work::F32(up::<i64>(bytes).map_err(err)?),
        Some(DType::U64) => Work::F32(up::<u64>(bytes).map_err(err)?),
        // bfloat16 is the high half of a float32: the promotion is exact.
        None if name == "torch.bfloat16" => {
            let b = all::<u16>(bytes).map_err(err)?;
            Work::F32(Cow::Owned(
                b.iter()
                    .map(|&h| f32::from_bits(u32::from(h) << 16))
                    .collect(),
            ))
        }
        _ => {
            return Err(PyTypeError::new_err(format!(
                "the plane's intensity operations take real data, got {name}"
            )));
        }
    };
    Ok(w)
}
