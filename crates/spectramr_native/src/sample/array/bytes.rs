//! `Array` by element type at run time: a byte buffer viewed as an array of a `DType`, a
//! zero-filled array of one, and the elements' bytes. Peak memory: `zeros_of` allocates the
//! array; the views allocate nothing.

use super::super::super::core::dtype::DType;
use super::super::super::core::error::{Error, Result};
use super::super::super::core::half::{BF16, F16};
use super::super::super::core::reader::{as_bytes, as_bytes_mut, cast};
use super::super::super::core::shape::numel;
use super::{Array, Data};
use num_complex::Complex;
use std::borrow::Cow;

impl<'a> Array<'a> {
    /// `bytes` viewed as an array of `dt` (bool as its uint8 bytes); a misaligned or short
    /// buffer is an error.
    pub fn view_bytes(dt: DType, shape: &[usize], bytes: &'a [u8]) -> Result<Array<'a>> {
        let n = numel(shape, dt.size())?;
        macro_rules! v {
            ($T:ty) => {
                Self::borrowed::<$T>(shape, cast::<$T>(bytes, n)?)
            };
        }
        match dt {
            DType::I8 => v!(i8),
            DType::U8 | DType::Bool => v!(u8),
            DType::I16 => v!(i16),
            DType::U16 => v!(u16),
            DType::I32 => v!(i32),
            DType::U32 => v!(u32),
            DType::I64 => v!(i64),
            DType::U64 => v!(u64),
            DType::F16 => v!(F16),
            DType::BF16 => v!(BF16),
            DType::F32 => v!(f32),
            DType::F64 => v!(f64),
            DType::C64 => v!(Complex<f32>),
            DType::C128 => v!(Complex<f64>),
        }
    }

    /// Zero-filled, of any element type the plane holds.
    pub fn zeros_of(dt: DType, shape: &[usize]) -> Result<Array<'static>> {
        match dt {
            DType::I8 => Self::zeros::<i8>(shape),
            DType::U8 => Self::zeros::<u8>(shape),
            DType::I16 => Self::zeros::<i16>(shape),
            DType::U16 => Self::zeros::<u16>(shape),
            DType::I32 => Self::zeros::<i32>(shape),
            DType::U32 => Self::zeros::<u32>(shape),
            DType::I64 => Self::zeros::<i64>(shape),
            DType::U64 => Self::zeros::<u64>(shape),
            DType::F16 => Self::zeros::<F16>(shape),
            DType::BF16 => Self::zeros::<BF16>(shape),
            DType::F32 => Self::zeros::<f32>(shape),
            DType::F64 => Self::zeros::<f64>(shape),
            DType::C64 => Self::zeros::<Complex<f32>>(shape),
            DType::C128 => Self::zeros::<Complex<f64>>(shape),
            DType::Bool => Err(Error::Type("an array holds bool as its uint8 bytes".into())),
        }
    }

    /// The elements' bytes.
    pub fn bytes(&self) -> &[u8] {
        each!(&self.data, c => as_bytes(&c[..]))
    }

    /// The bytes of an owned array, writable; a borrowed one is read-only and refuses.
    pub fn bytes_mut(&mut self) -> Result<&mut [u8]> {
        each!(&mut self.data, c => match c {
            Cow::Owned(v) => Ok(as_bytes_mut(v.as_mut_slice())),
            Cow::Borrowed(_) => Err(Error::Value("a borrowed array is read-only".into())),
        })
    }
}
