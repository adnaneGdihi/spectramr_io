//! `WriterService.cast` (`data/writers/service.py:127`): a declared output dtype applied to a real
//! array, numpy's arithmetic bit for bit, read through a `core::strided` view a chunk at a time.
//!
//! - float targets are `astype`: one rounding, numpy's NaN bits (`F16::from_*_numpy`).
//! - integer targets are `np.clip(np.round(x), lo, hi).astype(t)`: half to even, then the clip
//!   with the bounds in the source dtype (NEP 50), then the conversion.
//! - an integer source whose dtype cannot hold a bound raises numpy's `OverflowError` (NEP 50).
//! - where numpy's conversion is undefined the cast raises: NaN (unless [`NanRule::Zero`], what
//!   numpy gives on x86 and the owner writes) and a float16 bound that rounds past the range
//!   (float16(32767) is 32768, float16(65535) is inf).
//!
//! Peak memory: one `CHUNK` of source elements when the view is not C-contiguous.

use super::super::core::dtype::{BoolByte, DType};
use super::super::core::error::{Error, Result};
use super::super::core::half::F16;
use super::super::core::strided::View;
use super::super::kernels::math::elementwise::same_len;

const CHUNK: usize = 1 << 14;

/// What a NaN becomes in an integer output.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NanRule {
    Raise,
    /// numpy's undefined float-to-int cast as x86 gives it, which the owner writes.
    Zero,
}

/// The output buffer, one variant per `OUTPUT_DTYPES` entry.
pub enum Out<'a> {
    F16(&'a mut [F16]),
    F32(&'a mut [f32]),
    I16(&'a mut [i16]),
    U16(&'a mut [u16]),
}

/// One source element, its type kept so identity casts keep NaN bits.
#[derive(Clone, Copy)]
enum Val {
    Int(i128),
    H(F16),
    S(f32),
    D(f64),
}

trait Load: Copy {
    const N: usize;
    fn load(b: &[u8], big: bool) -> Val;
}

macro_rules! load {
    ($($t:ty => $variant:ident),*) => {$(
        impl Load for $t {
            const N: usize = std::mem::size_of::<$t>();
            fn load(b: &[u8], big: bool) -> Val {
                let a = b.try_into().unwrap_or([0; std::mem::size_of::<$t>()]);
                let x = if big { <$t>::from_be_bytes(a) } else { <$t>::from_le_bytes(a) };
                Val::$variant(x.into())
            }
        }
    )*};
}
load!(i8 => Int, u8 => Int, i16 => Int, u16 => Int, i32 => Int, u32 => Int, i64 => Int,
      u64 => Int, f32 => S, f64 => D);

impl Load for F16 {
    const N: usize = 2;
    fn load(b: &[u8], big: bool) -> Val {
        let a = [b[0], b[1]];
        Val::H(F16(if big {
            u16::from_be_bytes(a)
        } else {
            u16::from_le_bytes(a)
        }))
    }
}

impl Load for BoolByte {
    const N: usize = 1;
    fn load(b: &[u8], _: bool) -> Val {
        Val::Int(i128::from(b[0] != 0))
    }
}

/// `(lo, hi)` of an integer target, `None` for a float one.
fn bounds(out: &Out) -> Option<(i128, i128)> {
    match out {
        Out::I16(_) => Some((i16::MIN.into(), i16::MAX.into())),
        Out::U16(_) => Some((0, u16::MAX.into())),
        _ => None,
    }
}

fn target_name(out: &Out) -> &'static str {
    match out {
        Out::F16(_) => "float16",
        Out::F32(_) => "float32",
        Out::I16(_) => "int16",
        Out::U16(_) => "uint16",
    }
}

fn int_range(src: DType) -> Option<(i128, i128)> {
    Some(match src {
        DType::I8 => (i8::MIN.into(), i8::MAX.into()),
        DType::U8 => (0, u8::MAX.into()),
        DType::I16 => (i16::MIN.into(), i16::MAX.into()),
        DType::U16 => (0, u16::MAX.into()),
        DType::I32 => (i32::MIN.into(), i32::MAX.into()),
        DType::U32 => (0, u32::MAX.into()),
        DType::I64 => (i64::MIN.into(), i64::MAX.into()),
        DType::U64 => (0, u64::MAX.into()),
        _ => return None,
    })
}

/// The refusals that depend on the dtypes only, in the owner's order.
pub fn check(src: DType, target: &str, int_bounds: Option<(i128, i128)>) -> Result<()> {
    if src.is_complex() {
        return Err(Error::Value(format!(
            "casting a complex array to {target} drops the imaginary part; \
             write the magnitude or the real and imaginary parts explicitly"
        )));
    }
    if src == DType::BF16 {
        return Err(Error::Type("bfloat16 is not a numpy dtype".into()));
    }
    if let (Some((lo, hi)), Some((smin, smax))) = (int_bounds, int_range(src)) {
        for b in [lo, hi] {
            if b < smin || b > smax {
                return Err(Error::Overflow(format!(
                    "Python integer {b} out of bounds for {}",
                    src.name()
                )));
            }
        }
    }
    Ok(())
}

/// The clip bounds as the source float dtype holds them.
fn float_bounds(v: Val, lo: i128, hi: i128) -> (f64, f64) {
    let held = |b: i128| match v {
        Val::H(_) => F16::from_f32(b as f32).to_f64(),
        _ => b as f64,
    };
    (held(lo), held(hi))
}

fn to_int(v: Val, lo: i128, hi: i128, nan: NanRule, t: &str) -> Result<i128> {
    let x = match v {
        Val::Int(i) => return Ok(i.clamp(lo, hi)),
        Val::H(h) => h.to_f64(),
        Val::S(s) => f64::from(s),
        Val::D(d) => d,
    };
    if x.is_nan() {
        return match nan {
            NanRule::Zero => Ok(0),
            NanRule::Raise => Err(Error::Value(format!(
                "NaN has no {t} value; numpy's cast is undefined (the owner writes 0: nan='zero')"
            ))),
        };
    }
    let (flo, fhi) = float_bounds(v, lo, hi);
    let c = x.round_ties_even().max(flo).min(fhi);
    if c < lo as f64 || c > hi as f64 {
        return Err(Error::Value(format!(
            "float16 {x} clips to {c}, outside {t}: float16 cannot hold the bound, so numpy's \
             cast is undefined"
        )));
    }
    Ok(c as i128)
}

fn to_f16(v: Val) -> F16 {
    match v {
        Val::Int(i) => F16::from_f32(i as f32),
        Val::H(h) => h,
        Val::S(s) => F16::from_f32_numpy(s),
        Val::D(d) => F16::from_f64_numpy(d),
    }
}

fn to_f32(v: Val) -> f32 {
    match v {
        Val::Int(i) => i as f32,
        Val::H(h) => h.to_f32(),
        Val::S(s) => s,
        Val::D(d) => d as f32,
    }
}

/// `f` over every element of `view` in C order, into `dst`.
fn drive<S: Load, D>(
    view: &View,
    big: bool,
    dst: &mut [D],
    f: &impl Fn(Val) -> Result<D>,
) -> Result<()> {
    same_len(view.len(), dst.len())?;
    let run = |bytes: &[u8], dst: &mut [D]| -> Result<()> {
        for (o, b) in dst.iter_mut().zip(bytes.chunks_exact(S::N)) {
            *o = f(S::load(b, big))?;
        }
        Ok(())
    };
    if let Some(bytes) = view.as_c_bytes() {
        return run(bytes, dst);
    }
    let mut buf = vec![0u8; CHUNK.min(view.len()) * S::N];
    for (k, part) in dst.chunks_mut(CHUNK).enumerate() {
        let bytes = &mut buf[..part.len() * S::N];
        view.gather(k * CHUNK, bytes);
        run(bytes, part)?;
    }
    Ok(())
}

fn by_source<D>(
    view: &View,
    src: DType,
    big: bool,
    dst: &mut [D],
    f: impl Fn(Val) -> Result<D>,
) -> Result<()> {
    match src {
        DType::Bool => drive::<BoolByte, D>(view, big, dst, &f),
        DType::I8 => drive::<i8, D>(view, big, dst, &f),
        DType::U8 => drive::<u8, D>(view, big, dst, &f),
        DType::I16 => drive::<i16, D>(view, big, dst, &f),
        DType::U16 => drive::<u16, D>(view, big, dst, &f),
        DType::I32 => drive::<i32, D>(view, big, dst, &f),
        DType::U32 => drive::<u32, D>(view, big, dst, &f),
        DType::I64 => drive::<i64, D>(view, big, dst, &f),
        DType::U64 => drive::<u64, D>(view, big, dst, &f),
        DType::F16 => drive::<F16, D>(view, big, dst, &f),
        DType::F32 => drive::<f32, D>(view, big, dst, &f),
        DType::F64 => drive::<f64, D>(view, big, dst, &f),
        DType::BF16 | DType::C64 | DType::C128 => check(src, "a real dtype", None),
    }
}

/// Cast every element of `view` (dtype `src`, big-endian when `big`) into `out`, in C order.
pub fn cast(view: &View, src: DType, big: bool, nan: NanRule, out: Out) -> Result<()> {
    let t = target_name(&out);
    let ib = bounds(&out);
    check(src, t, ib)?;
    let (lo, hi) = ib.unwrap_or((0, 0));
    let int = move |v| to_int(v, lo, hi, nan, t);
    match out {
        Out::F16(d) => by_source(view, src, big, d, |v| Ok(to_f16(v))),
        Out::F32(d) => by_source(view, src, big, d, |v| Ok(to_f32(v))),
        Out::I16(d) => by_source(view, src, big, d, |v| int(v).map(|i| i as i16)),
        Out::U16(d) => by_source(view, src, big, d, |v| int(v).map(|i| i as u16)),
    }
}

#[cfg(test)]
#[path = "cast_output_tests.rs"]
mod tests;
