//! `WriterService.cast` (`data/writers/service.py:127`): a declared output dtype applied to a real
//! array, numpy's arithmetic bit for bit, read through a `core::strided` view a chunk at a time.
//!
//! - float targets are `astype`: one rounding, numpy's NaN bits (`F16::from_*_numpy`).
//! - integer targets are `np.clip(np.round(x), lo, hi).astype(t)`: half to even, then the clip
//!   with the bounds in the source dtype (NEP 50), then the conversion.
//! - an integer source whose dtype cannot hold a bound raises numpy's `OverflowError` (NEP 50).
//! - where numpy's conversion is undefined the cast raises: NaN (numpy gives 0 on x86 and the
//!   owner writes it; the owner ruled 2026-12-05 that the Rust writer raises) and a float16 bound
//!   that rounds past the range (float16(32767) is 32768, float16(65535) is inf).
//!
//! A contiguous native-endian view of a float32/float64 or integer source takes the typed path
//! (`cast_output_fast.rs`); every other view goes element by element here.
//!
//! Peak memory: one `CHUNK` of source elements when the view is not C-contiguous.

use super::super::core::dtype::{BoolByte, DType};
use super::super::core::error::{Error, Result};
use super::super::core::half::F16;
use super::super::core::scoped_par;
use super::super::core::strided::View;
use super::super::kernels::math::elementwise::same_len;
use super::cast_output_fast as fast;

const CHUNK: usize = 1 << 14;
const RNE: f64 = 6_755_399_441_055_744.0;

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

/// What a NaN does in a cast to an integer dtype: plan rule `writer.cast_nan`, which an integer
/// cast requires. The owner writes numpy's undefined 0; the owner ruled 2026-12-05 that the plane
/// raises, so `raise` is the one value served.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CastNan {
    Raise,
}

impl CastNan {
    pub const NAMES: [(&'static str, CastNan); 1] = [("raise", CastNan::Raise)];
}

/// An integer target's bounds, exact and as a float16 source holds them, computed once.
#[derive(Clone, Copy)]
struct Bounds {
    lo: i128,
    hi: i128,
    exact: (f64, f64),
    half: (f64, f64),
}

impl Bounds {
    fn new((lo, hi): (i128, i128)) -> Self {
        let half = |b: i128| F16::from_f32(b as f32).to_f64();
        Bounds {
            lo,
            hi,
            exact: (lo as f64, hi as f64),
            half: (half(lo), half(hi)),
        }
    }
}

fn to_int(v: Val, b: Bounds, t: &str, nan: CastNan) -> Result<i64> {
    let x = match v {
        Val::Int(i) => return Ok(i.clamp(b.lo, b.hi) as i64),
        Val::H(h) => h.to_f64(),
        Val::S(s) => f64::from(s),
        Val::D(d) => d,
    };
    if x.is_nan() {
        let CastNan::Raise = nan;
        return Err(Error::Value(format!(
            "NaN has no {t} value; numpy's cast is undefined (the Python writer stores 0)"
        )));
    }
    let (flo, fhi) = if matches!(v, Val::H(_)) {
        b.half
    } else {
        b.exact
    };
    // Rounding commutes with a clip to integer bounds; once clipped, adding and removing 1.5 * 2^52
    // rounds half to even exactly, where `round_ties_even` is a libm call below SSE4.1.
    let c = x.max(flo).min(fhi);
    let c = if c.is_finite() { (c + RNE) - RNE } else { c };
    if c < b.exact.0 || c > b.exact.1 {
        return Err(Error::Value(format!(
            "float16 {x} clips to {c}, outside {t}: float16 cannot hold the bound, so numpy's \
             cast is undefined"
        )));
    }
    // `as i128` would be a compiler-rt call per element; the clipped value fits i64.
    Ok(c as i64)
}

/// One rounding to f32, through i64 (a single instruction) whenever the value fits.
fn int_f32(i: i128) -> f32 {
    match i64::try_from(i) {
        Ok(i) => i as f32,
        Err(_) => i as f32,
    }
}

fn to_f16(v: Val) -> F16 {
    match v {
        Val::Int(i) => F16::from_f32(int_f32(i)),
        Val::H(h) => h,
        Val::S(s) => F16::from_f32_numpy(s),
        Val::D(d) => F16::from_f64_numpy(d),
    }
}

fn to_f64(v: Val) -> f64 {
    match v {
        Val::Int(i) => i as f64,
        Val::H(h) => h.to_f64(),
        Val::S(s) => f64::from(s),
        Val::D(d) => d,
    }
}

fn to_f32(v: Val) -> f32 {
    match v {
        Val::Int(i) => int_f32(i),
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
pub fn cast(view: &View, src: DType, big: bool, out: Out, nan: Option<CastNan>) -> Result<()> {
    cast_threads(view, src, big, out, None, nan, scoped_par::threads()?)
}

/// [`cast`] of `x.astype(float64) * scale + offset` when `affine` is set (numpy's two roundings,
/// so the cast sees a float64), on `threads` threads (typed path only; bytes independent of it).
/// An integer target needs `nan` (rule `writer.cast_nan`); a float target does not read it.
pub fn cast_threads(
    view: &View,
    src: DType,
    big: bool,
    mut out: Out,
    affine: Option<(f64, f64)>,
    nan: Option<CastNan>,
    threads: usize,
) -> Result<()> {
    let t = target_name(&out);
    let ib = bounds(&out);
    let seen = if affine.is_some() && !src.is_complex() {
        DType::F64
    } else {
        src
    };
    check(seen, t, ib)?;
    let nan = match (ib, nan) {
        (_, Some(n)) => n,
        // A float target never reaches `to_int`, so the rule is not read.
        (None, None) => CastNan::Raise,
        (Some(_), None) => {
            return Err(Error::Value(format!(
                "a cast to {t} needs the writer.cast_nan rule; served: {:?}",
                CastNan::NAMES.map(|(n, _)| n)
            )));
        }
    };
    let narrow = ib.map_or((0, 0), |(lo, hi)| (lo as i32, hi as i32));
    if !big && let Some(Ok(())) = fast::cast(view, src, &mut out, narrow, affine, threads) {
        return Ok(());
    }
    let b = Bounds::new(ib.unwrap_or((0, 0)));
    let pre = move |v: Val| match affine {
        None => v,
        Some((s, o)) => Val::D(to_f64(v) * s + o),
    };
    let int = move |v| to_int(pre(v), b, t, nan);
    match out {
        Out::F16(d) => by_source(view, src, big, d, |v| Ok(to_f16(pre(v)))),
        Out::F32(d) => by_source(view, src, big, d, |v| Ok(to_f32(pre(v)))),
        Out::I16(d) => by_source(view, src, big, d, |v| int(v).map(|i| i as i16)),
        Out::U16(d) => by_source(view, src, big, d, |v| int(v).map(|i| i as u16)),
    }
}

#[cfg(test)]
#[path = "cast_output_tests.rs"]
mod tests;
