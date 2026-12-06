//! The float an intensity operation computes in: torch's `.float()` promotion of the stored
//! dtype, as one Rust pass over the voxels instead of a tensor copy.
//!
//! float32 is read in place; float64 is read in place where the owner keeps it (bias field,
//! noise) and rounded to float32 where it calls `.float()` (z-normalisation, gamma); every other
//! real dtype is cast to float32 with torch's conversion (`sample::cast::ToFloat`; bfloat16 by
//! widening its bits, which is exact). Complex data is refused by name. Peak memory: one float32
//! copy of the voxels when the stored dtype is not float32 (or a kept float64).

use super::super::core::dtype::{BoolByte, DType};
use super::super::core::error::{Error, Result};
use super::super::core::half::{BF16, F16};
use super::super::core::limits::try_zeroed;
use super::super::core::reader::{Sample, cast};
use super::super::sample::cast::{ToFloat, cast_real};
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

/// The voxels `bytes` of dtype `dt` as the float the operation computes in.
pub fn working(dt: DType, bytes: &[u8], keep_f64: bool) -> Result<Work<'_>> {
    Ok(match dt {
        DType::F32 => Work::F32(Cow::Borrowed(all::<f32>(bytes)?)),
        DType::F64 if keep_f64 => Work::F64(all::<f64>(bytes)?),
        DType::F64 => Work::F32(up::<f64>(bytes)?),
        DType::F16 => Work::F32(up::<F16>(bytes)?),
        DType::Bool => Work::F32(up::<BoolByte>(bytes)?),
        DType::U8 => Work::F32(up::<u8>(bytes)?),
        DType::I8 => Work::F32(up::<i8>(bytes)?),
        DType::I16 => Work::F32(up::<i16>(bytes)?),
        DType::I32 => Work::F32(up::<i32>(bytes)?),
        DType::U16 => Work::F32(up::<u16>(bytes)?),
        DType::U32 => Work::F32(up::<u32>(bytes)?),
        DType::I64 => Work::F32(up::<i64>(bytes)?),
        DType::U64 => Work::F32(up::<u64>(bytes)?),
        DType::BF16 => Work::F32(Cow::Owned(
            all::<BF16>(bytes)?.iter().map(|&h| h.to_f32()).collect(),
        )),
        DType::C64 | DType::C128 => {
            return Err(Error::Type(format!(
                "the plane's intensity operations take real data, got torch.{}",
                dt.name()
            )));
        }
    })
}
