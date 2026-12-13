//! Elementwise ops over real float32 / float64, and |z| of complex: the intensity primitives the
//! inventory lists (summary (a)). float16 is refused by the binding, as `compute_real` refuses it.
//!
//! Equivalence to torch 2.13 CPU on AVX-512 (measured by `test_math.py`):
//! - bitwise: `abs`, `sign` (`(0 < x) - (x < 0)`, so NaN and -0.0 give +0, as torch),
//!   `scale_offset` (`x * a` then `+ b`, two roundings, never fused), `clamp` (NaN propagates;
//!   `lo > hi` gives `hi` everywhere), `nan_to_num`, `pow` at torch's fast paths (2, 3, -0.5, -1,
//!   -2), and complex64 `magnitude` (the float64 `sqrt(re^2 + im^2)` rounded once, which is
//!   glibc `hypotf` and torch's complex64 `abs`).
//! - within 1 ulp, bound asserted: `sqrt` and `pow(0.5)` (torch's vector sqrt is SLEEF's, not
//!   correctly rounded; this one is IEEE), `exp`, `log1p`, `expm1`, other `pow` (SLEEF against
//!   the platform libm), complex128 `magnitude` (libm `hypot`).
//!
//! Parallel over [`CHUNK`]-element pieces; each element depends on its input only, so the result
//! is independent of the thread count. SIMD: the arithmetic loops are compiled per instruction set
//! (`multiversion`); libm calls stay scalar. Peak memory: the output only.

use super::super::super::core::error::{Error, Result};
use super::super::super::core::scoped_par;
use super::Real;
use super::canon::canon;
use super::elem::Elem;
use multiversion::multiversion;
use num_complex::Complex;

/// 16 Ki elements: 128 KiB in and out at float64, inside a 256 KiB L2.
pub const CHUNK: usize = 16 * 1024;

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Unary {
    Abs,
    Sqrt,
    Sign,
    Exp,
    Log1p,
    Expm1,
    ScaleOffset {
        scale: f64,
        offset: f64,
    },
    Clamp {
        lo: Option<f64>,
        hi: Option<f64>,
    },
    Pow {
        p: f64,
    },
    /// `pow` with torch's exact exponents as for [`Unary::Pow`] and any other exponent through
    /// [`Real::pow_row`], the CPU gamma owner.
    Gamma {
        p: f64,
    },
    NanToNum {
        nan: f64,
        posinf: Option<f64>,
        neginf: Option<f64>,
    },
}

impl Unary {
    pub fn parse(name: &str, a: Option<f64>, b: Option<f64>, c: Option<f64>) -> Result<Unary> {
        let need = |v: Option<f64>, what: &str| {
            v.ok_or_else(|| Error::Value(format!("op {name:?} needs {what}")))
        };
        Ok(match name {
            "abs" => Unary::Abs,
            "sqrt" => Unary::Sqrt,
            "sign" => Unary::Sign,
            "exp" => Unary::Exp,
            "log1p" => Unary::Log1p,
            "expm1" => Unary::Expm1,
            "scale_offset" => Unary::ScaleOffset {
                scale: need(a, "a (scale)")?,
                offset: b.unwrap_or(0.0),
            },
            "clamp" => Unary::Clamp { lo: a, hi: b },
            "pow" => Unary::Pow {
                p: need(a, "a (exponent)")?,
            },
            "nan_to_num" => Unary::NanToNum {
                nan: a.unwrap_or(0.0),
                posinf: b,
                neginf: c,
            },
            _ => {
                return Err(Error::Value(format!(
                    "unknown op {name:?}; one of abs, sqrt, sign, exp, log1p, expm1, \
                     scale_offset, clamp, pow, nan_to_num"
                )));
            }
        })
    }
}

#[multiversion(targets("x86_64+avx512f+avx512vl", "x86_64+avx2+fma"))]
fn map<T: Real, F: Fn(T) -> T>(src: &[T], dst: &mut [T], f: F) {
    for (o, &x) in dst.iter_mut().zip(src) {
        *o = f(x);
    }
}

pub fn clamp<T: Real>(x: T, lo: Option<T>, hi: Option<T>) -> T {
    if x.is_nan() {
        return x;
    }
    let y = match lo {
        Some(l) if x < l => l,
        _ => x,
    };
    match hi {
        Some(h) if y > h => h,
        _ => y,
    }
}

fn chunk<T: Real>(op: Unary, src: &[T], dst: &mut [T]) {
    let one = T::from_f64(1.0);
    match op {
        Unary::Abs => map(src, dst, |x| x.abs()),
        Unary::Sqrt => map(src, dst, |x| x.sqrt()),
        Unary::Sign => map(src, dst, sign),
        Unary::Exp => map(src, dst, |x| x.exp()),
        Unary::Log1p => map(src, dst, |x| x.ln_1p()),
        Unary::Expm1 => map(src, dst, |x| x.exp_m1()),
        Unary::ScaleOffset { scale, offset } => {
            let (a, b) = (T::from_f64(scale), T::from_f64(offset));
            map(src, dst, |x| x * a + b)
        }
        Unary::Clamp { lo, hi } => {
            let (l, h) = (lo.map(T::from_f64), hi.map(T::from_f64));
            map(src, dst, |x| clamp(x, l, h))
        }
        Unary::Pow { p: 2.0 } | Unary::Gamma { p: 2.0 } => map(src, dst, |x| x * x),
        Unary::Pow { p: 3.0 } | Unary::Gamma { p: 3.0 } => map(src, dst, |x| x * x * x),
        // torch's pow(x, 0.5) is its sqrt: sqrt(-inf) = NaN and sqrt(-0) = -0, unlike C pow.
        Unary::Pow { p: 0.5 } | Unary::Gamma { p: 0.5 } => map(src, dst, |x| x.sqrt()),
        Unary::Pow { p: -0.5 } | Unary::Gamma { p: -0.5 } => map(src, dst, |x| one / x.sqrt()),
        Unary::Pow { p: -1.0 } | Unary::Gamma { p: -1.0 } => map(src, dst, |x| one / x),
        Unary::Pow { p: -2.0 } | Unary::Gamma { p: -2.0 } => map(src, dst, |x| one / (x * x)),
        Unary::Pow { p } => {
            let e = T::from_f64(p);
            map(src, dst, |x| x.powf(e))
        }
        Unary::Gamma { p } => T::pow_row(src, p, dst),
        Unary::NanToNum {
            nan,
            posinf,
            neginf,
        } => {
            let n = T::from_f64(nan);
            let pi = posinf.map_or(T::MAX, T::from_f64);
            let ni = neginf.map_or(T::LOWEST, T::from_f64);
            map(src, dst, |x| {
                if x.is_nan() {
                    n
                } else if x == T::INFINITY {
                    pi
                } else if x == T::NEG_INFINITY {
                    ni
                } else {
                    x
                }
            })
        }
    }
}

/// torch's `sign`: `(0 < x) - (x < 0)`, so NaN and -0.0 give +0.
#[inline]
pub fn sign<T: Real>(x: T) -> T {
    T::from_f64(f64::from(u8::from(T::ZERO < x)) - f64::from(u8::from(x < T::ZERO)))
}

/// An elementwise op's input and output hold as many elements.
pub fn same_len(a: usize, b: usize) -> Result<()> {
    if a != b {
        return Err(Error::Value(format!("input has {a} elements, output {b}")));
    }
    Ok(())
}

/// numpy's `x ** p` for float64 operands: its fast paths for 0, 1, 2, 0.5 and -1, else `pow`
/// (an integer exponent is the same `p as f64`).
pub fn npow(x: f64, p: f64) -> f64 {
    match p {
        0.0 => 1.0,
        1.0 => x,
        2.0 => x * x,
        0.5 => x.sqrt(),
        -1.0 => 1.0 / x,
        _ => x.powf(p),
    }
}

/// `z * r` as torch multiplies a complex by a real: the complex product with `(r, 0)`,
/// `(a r - b 0, a 0 + b r)`, so an infinite part turns the other into NaN as torch's does.
#[inline(always)]
pub fn mul_real<T: Real>(z: Complex<T>, r: T) -> Complex<T> {
    Complex::new(z.re * r - z.im * T::ZERO, z.re * T::ZERO + z.im * r)
}

/// `o *= f` elementwise: the one loop both modes of [`mul_field_threads`] run. Rust never
/// contracts `a b - c d` into an FMA, so every target computes the same bits.
#[multiversion(targets("x86_64+avx512f+avx512vl", "x86_64+avx2+fma"))]
fn times_in_place<E: Elem>(o: &mut [E], f: &[f32]) {
    o.iter_mut()
        .zip(f)
        .for_each(|(o, &f)| *o = o.scale(f).canon());
}

/// `o *= f` elementwise, the same compiled loop as [`mul_field_threads`] (so the same bits).
pub fn scale_by<E: Elem>(o: &mut [E], f: &[f32]) {
    times_in_place(o, f);
}

/// `out = x * field` plane by plane (`x = None`: in place). `field` holds `g` planes of `n`
/// elements and `out` a multiple of `g` planes; consecutive equal runs of `out`'s planes share one
/// field plane (`g = 1`: one field broadcast over every plane).
pub fn mul_field_threads<E: Elem>(
    x: Option<&[E]>,
    field: &[f32],
    n: usize,
    out: &mut [E],
    threads: usize,
) -> Result<()> {
    if let Some(x) = x {
        same_len(x.len(), out.len())?;
    }
    let g = if n > 0 && field.len().is_multiple_of(n) {
        field.len() / n
    } else {
        0
    };
    if g == 0 || !out.len().is_multiple_of(n) || !(out.len() / n).is_multiple_of(g) {
        return Err(Error::Value(format!(
            "field of {} elements in planes of {n} for {} values",
            field.len(),
            out.len()
        )));
    }
    let per = out.len() / n / g;
    let t = scoped_par::threads_for(std::mem::size_of_val(out), threads);
    scoped_par::try_for_each_run(out, n, t, |first, run| -> Result<()> {
        for (k, plane) in run.chunks_exact_mut(n).enumerate() {
            let p = first + k;
            let f = &field[p / per * n..(p / per + 1) * n];
            match x {
                // Copy a cache-sized piece, then the one in-place loop: the same code (and NaN
                // signs) as `x = None`, still one pass over memory.
                Some(x) => {
                    let src = &x[p * n..(p + 1) * n];
                    let pieces = plane.chunks_mut(CHUNK).zip(src.chunks(CHUNK));
                    for ((o, s), f) in pieces.zip(f.chunks(CHUNK)) {
                        o.copy_from_slice(s);
                        times_in_place(o, f);
                    }
                }
                None => times_in_place(plane, f),
            }
        }
        Ok(())
    })
}

/// `a + b` as torch adds complex tensors: `a + alpha b` with `alpha = (1, 0)` multiplied out, so
/// an infinite part of `b` turns its other part into NaN (`(1 + 2j) + inf` is `inf + nanj`).
#[inline(always)]
pub fn add_alpha<T: Real>(a: Complex<T>, b: Complex<T>) -> Complex<T> {
    Complex::new(
        a.re + (b.re - b.im * T::ZERO),
        a.im + (b.re * T::ZERO + b.im),
    )
}

/// `f(start, piece)` over `buf` cut into `CHUNK`-element pieces at fixed offsets (`start` is the
/// piece's first index), the pieces split across `threads`. A piece's work that depends only on
/// `start` gives a result independent of the thread count.
pub fn try_for_chunks<T: Send>(
    buf: &mut [T],
    threads: usize,
    f: impl Fn(usize, &mut [T]) -> Result<()> + Sync,
) -> Result<()> {
    scoped_par::try_for_each_run(buf, CHUNK, threads, |first, run| {
        for (k, piece) in run.chunks_mut(CHUNK).enumerate() {
            f((first + k) * CHUNK, piece)?;
        }
        Ok(())
    })
}

/// `f` over matching `CHUNK`-element pieces of `src` and `dst`, in runs across `threads`.
pub fn map_chunks<S: Sync, D: Send>(
    src: &[S],
    dst: &mut [D],
    threads: usize,
    f: impl Fn(&[S], &mut [D]) + Sync,
) -> Result<()> {
    same_len(src.len(), dst.len())?;
    try_for_chunks(dst, threads, |start, d| {
        f(&src[start..start + d.len()], d);
        Ok(())
    })
}

pub fn unary_threads<T: Real>(op: Unary, src: &[T], dst: &mut [T], threads: usize) -> Result<()> {
    map_chunks(src, dst, threads, |s, d| {
        chunk(op, s, d);
        d.iter_mut().for_each(|v| *v = canon(*v));
    })
}

pub fn unary_into<T: Real>(op: Unary, src: &[T], dst: &mut [T]) -> Result<()> {
    unary_threads(op, src, dst, scoped_par::threads()?)
}

/// complex64 through `cmag`'s SIMD blocks (bitwise `hypotf`), complex128 through scalar `hypot`.
fn magnitude_chunk<T: Real>(src: &[Complex<T>], dst: &mut [T]) {
    T::magnitudes(src, dst)
}

/// `|z|` as torch's complex `abs` (hypot semantics: overflow-free, `hypot(inf, nan) = inf`).
pub fn magnitude_threads<T: Real>(src: &[Complex<T>], dst: &mut [T], threads: usize) -> Result<()> {
    map_chunks(src, dst, threads, |s, d| {
        magnitude_chunk(s, d);
        d.iter_mut().for_each(|v| *v = canon(*v));
    })
}

pub fn magnitude_into<T: Real>(src: &[Complex<T>], dst: &mut [T]) -> Result<()> {
    magnitude_threads(src, dst, scoped_par::threads()?)
}
