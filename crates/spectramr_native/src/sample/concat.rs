//! `torch.cat(parts, dim=0)` of float arrays: torch's shape rule (`kernels::math::cat`), then
//! its promotion: every part is cast to the widest float dtype first (float16 -> 32 -> 64 is
//! lossless), as the plane's dataset reads and head stages concatenate. One owner for both the
//! sources that join their inputs and the stage that joins a role.

use super::super::core::dtype::DType;
use super::super::core::error::{Error, Result};
use super::super::core::half::F16;
use super::super::kernels::math::cat::{cat_bytes, cat_shape};
use super::array::Array;
use super::cast::cast_real;

/// The wider of two float dtypes (`torch.cat`'s promotion of float16/32/64).
fn wider(a: DType, b: DType) -> DType {
    let rank = |d: DType| {
        [DType::F16, DType::F32, DType::F64]
            .iter()
            .position(|&x| x == d)
    };
    if rank(b) > rank(a) { b } else { a }
}

/// `p` cast to the float dtype `to`.
fn widened(p: &Array<'_>, to: DType) -> Result<Array<'static>> {
    let mut out = Array::zeros_of(to, p.shape())?;
    macro_rules! from {
        ($S:ty) => {
            match to {
                DType::F32 => cast_real(p.view::<$S>()?, out.view_mut::<f32>()?)?,
                DType::F64 => cast_real(p.view::<$S>()?, out.view_mut::<f64>()?)?,
                d => {
                    return Err(Error::Type(format!(
                        "torch.cat promotes no {} part to {}",
                        p.dtype().name(),
                        d.name()
                    )));
                }
            }
        };
    }
    match p.dtype() {
        DType::F16 => from!(F16),
        DType::F32 => from!(f32),
        d => {
            return Err(Error::Type(format!(
                "torch.cat promotes no {} part to {}",
                d.name(),
                to.name()
            )));
        }
    }
    Ok(out)
}

/// `torch.cat(parts, dim=0)` into a new array, with torch's checks and float promotion.
pub fn cat(parts: &[&Array<'_>]) -> Result<Array<'static>> {
    let shapes: Vec<&[usize]> = parts.iter().map(|p| p.shape()).collect();
    let shape = cat_shape(&shapes)?;
    let to = parts
        .iter()
        .map(|p| p.dtype())
        .fold(parts[0].dtype(), wider);
    let wide = parts
        .iter()
        .filter(|p| p.dtype() != to)
        .map(|p| widened(p, to))
        .collect::<Result<Vec<_>>>()?;
    let mut wide = wide.iter();
    let mut bytes: Vec<&[u8]> = Vec::with_capacity(parts.len());
    for p in parts {
        if p.dtype() == to {
            bytes.push(p.bytes());
        } else {
            let w = wide
                .next()
                .ok_or_else(|| Error::Runtime("internal: a widened part is missing".into()))?;
            bytes.push(w.bytes());
        }
    }
    let mut out = Array::zeros_of(to, &shape)?;
    cat_bytes(&bytes, out.bytes_mut()?)?;
    Ok(out)
}
