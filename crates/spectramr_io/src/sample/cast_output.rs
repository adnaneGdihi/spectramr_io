//! `WriterService.cast` (`data/writers/service.py:127`): a declared output dtype applied to a real
//! array, numpy's arithmetic bit for bit, on the one kernel (`core/cast_kernel.rs`).
//!
//! - float targets are `astype`: one rounding, numpy's NaN bits (`F16::from_*_numpy`).
//! - integer targets are `np.clip(np.round(x), lo, hi).astype(t)`: half to even, then the clip
//!   with the target's bounds as Python ints, then the conversion.
//! - an integer source raises numpy's NEP 50 `OverflowError` when a bound lies outside its dtype
//!   (uint8 -> int16, int8 -> uint16, int16 -> uint16, ...), as numpy did before 2.5 dropped such
//!   a bound (owner ruling 2026-12-19); [`check`] owns that rule. A bool source clips as 0/1, and
//!   an integer source whose dtype holds both bounds clips with them (int32 -> int16).
//! - where numpy's conversion is undefined the cast raises: NaN (numpy gives 0 on x86 and the
//!   owner writes it; the owner ruled 2026-12-05 that the Rust writer raises) and a float16 bound
//!   that rounds past the range (float16(32767) is 32768, float16(65535) is inf).
//!
//! The output is cut into `CHUNK` pieces over threads. A piece of a C-contiguous native-endian
//! source is cast in place; any other piece is gathered (a copy per contiguous row) into an
//! aligned scratch, swapped when big-endian, then cast. bool sources are cast as 0/1 bytes and
//! float16 sources widened to float32, both exact. Each element depends on its input only, so
//! the bytes do not depend on the thread count.
//!
//! Peak memory: the output plus one `CHUNK` of source elements per thread.

use super::super::core::cast_kernel::{self as kernel, Dst, Src, Target};
use super::super::core::dtype::DType;
use super::super::core::error::{Error, Result};
use super::super::core::half::F16;
use super::super::core::scoped_par;
use super::super::core::strided::View;
use super::super::kernels::math::elementwise::{CHUNK, same_len};

/// The refusals that depend on the dtypes only, in the owner's order, and the clip bounds the
/// kernel applies, which then always fit the source type: an integer source's are the target's
/// (a bound outside the source dtype raised), a bool source's are 0/1.
pub fn check(
    src: DType,
    target: &str,
    int_bounds: Option<(i128, i128)>,
) -> Result<Option<(i128, i128)>> {
    if src.is_complex() {
        return Err(Error::Value(format!(
            "casting a complex array to {target} drops the imaginary part; \
             write the magnitude or the real and imaginary parts explicitly"
        )));
    }
    if src == DType::BF16 {
        return Err(Error::Type("bfloat16 is not a numpy dtype".into()));
    }
    if let (Some((lo, hi)), Some((smin, smax))) = (int_bounds, src.int_range()) {
        // numpy meets `lo` first; no bound is dropped, unlike numpy 2.5's `_clip`.
        if let Some(b) = [lo, hi].into_iter().find(|b| !(smin..=smax).contains(b)) {
            return Err(Error::Overflow(format!(
                "Python integer {b} out of bounds for {}",
                src.name()
            )));
        }
    }
    Ok(int_bounds.map(|b| if src == DType::Bool { (0, 1) } else { b }))
}

fn nan_error(t: &str) -> Error {
    Error::Value(format!(
        "NaN has no {t} value; numpy's cast is undefined (the Python writer stores 0)"
    ))
}

/// The plan rule `writer.cast_nan`: the owner ruled 2026-12-05 that a NaN raises, so `raise` is
/// the one value served and the cast below always raises.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CastNan {
    Raise,
}

impl CastNan {
    pub const NAMES: [(&'static str, CastNan); 1] = [("raise", CastNan::Raise)];
}

/// numpy clips a float16 source with the bounds as float16 holds them; raise where that clip,
/// rounded, leaves the target (NaN first when it comes first, as numpy would meet it).
fn half_bounds<S: Src>(xs: &[S], (lo, hi): (i128, i128), t: &str) -> Result<()> {
    let half = |b: i128| F16::from_f32(b as f32).to_f64();
    let (flo, fhi) = (half(lo), half(hi));
    for &x in xs {
        let x = x.to_f64();
        if x.is_nan() {
            return Err(nan_error(t));
        }
        let c = x.max(flo).min(fhi).round_ties_even();
        if c < lo as f64 || c > hi as f64 {
            return Err(Error::Value(format!(
                "float16 {x} clips to {c}, outside {t}: float16 cannot hold the bound, so numpy's \
                 cast is undefined"
            )));
        }
    }
    Ok(())
}

fn bytes_mut<S: Src>(s: &mut [S]) -> &mut [u8] {
    // SAFETY: plain numbers; every bit pattern written through the bytes is a valid `S`.
    unsafe { std::slice::from_raw_parts_mut(s.as_mut_ptr().cast(), std::mem::size_of_val(s)) }
}

/// How a piece's stored elements become the kernel's source `S`.
#[derive(Clone, Copy, PartialEq)]
enum Load {
    Plain,
    Bool,
    Half,
}

/// Every element of `view` (stored as `S`, or as bool/float16 per `load`) into `dst`.
fn drive<S: Src, D: Dst>(
    view: &View,
    big: bool,
    load: Load,
    dst: &mut [D],
    ib: Option<(i128, i128)>,
    affine: Option<(f64, f64)>,
    threads: usize,
) -> Result<()> {
    let t = D::TARGET.name();
    let narrow = ib.map_or((0, 0), |(lo, hi)| (lo as i32, hi as i32));
    let whole = view.as_c_bytes().filter(|_| load == Load::Plain);
    let item = view.item();
    let n = scoped_par::threads_for(std::mem::size_of_val(dst), threads);
    scoped_par::try_for_each_run(dst, CHUNK, n, |first, out| {
        let (mut raw, mut wide) = (Vec::<u16>::new(), Vec::<S>::new());
        for (k, d) in out.chunks_mut(CHUNK).enumerate() {
            let at = first * CHUNK + k * CHUNK;
            if let Some(b) = whole {
                if kernel::cast_bytes::<S, D>(
                    &b[at * item..][..d.len() * item],
                    big,
                    d,
                    narrow,
                    affine,
                ) {
                    return Err(nan_error(t));
                }
                continue;
            }
            wide.resize(d.len(), S::default());
            match load {
                Load::Plain => view.gather(at, bytes_mut(&mut wide)),
                Load::Bool => {
                    let w = bytes_mut(&mut wide);
                    view.gather(at, w);
                    w.iter_mut().for_each(|x| *x = u8::from(*x != 0));
                }
                Load::Half => {
                    raw.resize(d.len(), 0);
                    view.gather(at, bytes_mut(&mut raw));
                    widen(&mut raw, big, bytes_mut(&mut wide));
                    if affine.is_none()
                        && let Some(b) = ib
                    {
                        half_bounds(&wide, b, t)?;
                    }
                }
            }
            let swap = big && load == Load::Plain;
            if kernel::cast_bytes::<S, D>(bytes_mut(&mut wide), swap, d, narrow, affine) {
                return Err(nan_error(t));
            }
        }
        Ok(())
    })
}

/// float16 bits (big-endian when `big`) to float32, exactly, into `out` (f32 bytes; `drive` runs
/// `Load::Half` with `S = f32`).
fn widen(raw: &mut [u16], big: bool, out: &mut [u8]) {
    for (h, o) in raw.iter_mut().zip(out.as_chunks_mut::<4>().0) {
        let bits = if big { h.swap_bytes() } else { *h };
        *o = F16(bits).to_f32().to_ne_bytes();
    }
}

/// Cast every element of `view` (dtype `src`, big-endian when `big`) into `dst`, in C order.
pub fn cast<D: Dst>(view: &View, src: DType, big: bool, dst: &mut [D]) -> Result<()> {
    cast_threads(view, src, big, dst, None, scoped_par::threads()?)
}

/// [`cast`] of `x.astype(float64) * scale + offset` when `affine` is set (numpy's two roundings,
/// so the cast sees a float64), on `threads` threads.
pub fn cast_threads<D: Dst>(
    view: &View,
    src: DType,
    big: bool,
    dst: &mut [D],
    affine: Option<(f64, f64)>,
    threads: usize,
) -> Result<()> {
    let t = D::TARGET.name();
    let seen = if affine.is_some() && !src.is_complex() {
        DType::F64
    } else {
        src
    };
    let b = check(seen, t, D::TARGET.bounds())?;
    same_len(view.len(), dst.len())?;
    let (v, a, n) = (view, affine, threads);
    match src {
        DType::Bool => drive::<u8, D>(v, big, Load::Bool, dst, b, a, n),
        DType::F16 => drive::<f32, D>(v, big, Load::Half, dst, b, a, n),
        _ => super::super::by_src!(src, S => drive::<S, D>(v, big, Load::Plain, dst, b, a, n),
            _ => check(src, "a real dtype", None).map(drop)),
    }
}

/// The output dtype named `name`, or the owner's refusal listing them.
pub fn target(name: &str) -> Result<Target> {
    Target::of(name).ok_or_else(|| {
        let listed: Vec<String> = Target::ALL
            .iter()
            .map(|t| format!("'{}'", t.name()))
            .collect();
        Error::Value(format!(
            "output dtype '{name}' is not one of [{}]",
            listed.join(", ")
        ))
    })
}

#[cfg(test)]
#[path = "cast_output_tests.rs"]
mod tests;

#[cfg(test)]
#[path = "cast_output_oracle_tests.rs"]
mod oracle_tests;
