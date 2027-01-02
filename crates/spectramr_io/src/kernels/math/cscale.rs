//! complex64 rows times float32 or complex64 factors, compiled per instruction set, for rows whose
//! inputs are all finite.
//!
//! The products are torch's: a real factor `r` as the complex `(r, 0)` ([`mul_real`]), a complex
//! one as `num_complex`'s `(a c - b d, a d + b c)`. On finite operands every step is one IEEE
//! rounding with no NaN to propagate (an overflow gives the same infinity, `inf - inf` the same
//! default NaN, in any lane order), so these loops return the scalar loop's bits. A row holding a
//! non-finite input is the caller's: it keeps its own scalar loop, so NaN signs never move.

use super::super::super::core::dtype::as_bytes;
use super::super::super::core::error::{Error, Result};
use super::super::super::core::scoped_par;
use super::elementwise::{mul_real, same_len, try_for_chunks};
use super::finite::{EXP32, special32};
use multiversion::multiversion;
use num_complex::Complex;

type C32 = Complex<f32>;

/// No infinity or NaN in `v`.
pub fn finite(v: &[f32]) -> bool {
    !special32(as_bytes(v))
}

/// No infinite or NaN part in `z`.
pub fn finite_c(z: &[C32]) -> bool {
    finite(as_f32(z))
}

/// The parts of `z`, `re` then `im` per element.
pub fn as_f32(z: &[C32]) -> &[f32] {
    // SAFETY: Complex<f32> is repr(C) of two f32s, so the slice is 2 len contiguous f32s.
    unsafe { std::slice::from_raw_parts(z.as_ptr().cast::<f32>(), 2 * z.len()) }
}

/// `row[i] = row[i] (f[i], 0)`.
#[multiversion(targets("x86_64+avx512f+avx512vl", "x86_64+avx2+fma"))]
pub fn real_row(row: &mut [C32], f: &[f32]) {
    row.iter_mut()
        .zip(f)
        .for_each(|(z, &r)| *z = mul_real(*z, r));
}

/// `out[i] = x[i] (f[i], 0)`, fused with the finiteness test of its operands: `true` when every part of `x`
/// and every `f` is finite, so `out` holds the scalar loop's bits. On `false` `out` is unspecified
/// and the caller redoes the row with its scalar loop.
#[multiversion(targets("x86_64+avx512f+avx512vl", "x86_64+avx2+fma"))]
pub fn real_row_from_finite(x: &[C32], out: &mut [C32], f: &[f32]) -> bool {
    let mut bad = 0u32;
    for ((o, &z), &r) in out.iter_mut().zip(x).zip(f) {
        bad |= (z.re.to_bits() & EXP32 == EXP32) as u32
            | (z.im.to_bits() & EXP32 == EXP32) as u32
            | (r.to_bits() & EXP32 == EXP32) as u32;
        *o = mul_real(z, r);
    }
    bad == 0
}

/// `row[i] = row[i] (r, 0)`.
#[multiversion(targets("x86_64+avx512f+avx512vl", "x86_64+avx2+fma"))]
pub fn real_const(row: &mut [C32], r: f32) {
    row.iter_mut().for_each(|z| *z = mul_real(*z, r));
}

/// `row[i] = row[i] m[i]`, the complex product.
#[multiversion(targets("x86_64+avx512f+avx512vl", "x86_64+avx2+fma"))]
pub fn complex_row(row: &mut [C32], m: &[C32]) {
    row.iter_mut().zip(m).for_each(|(z, &m)| *z *= m);
}

/// `row[i] = row[i] m`, the complex product.
#[multiversion(targets("x86_64+avx512f+avx512vl", "x86_64+avx2+fma"))]
pub fn complex_const(row: &mut [C32], m: C32) {
    row.iter_mut().for_each(|z| *z *= m);
}

/// `out = x f`: `f` holds planes of `n` factors, each shared by an equal run of `out`'s planes
/// (the complex `mul_field_threads`, its threads splitting a plane too).
pub fn complex_planes_threads(
    x: &[C32],
    f: &[C32],
    n: usize,
    out: &mut [C32],
    threads: usize,
) -> Result<()> {
    same_len(x.len(), out.len())?;
    if n == 0 || f.is_empty() || !f.len().is_multiple_of(n) || !out.len().is_multiple_of(f.len()) {
        return Err(Error::Value(format!(
            "factor of {} elements in planes of {n} for {} values",
            f.len(),
            out.len()
        )));
    }
    let per = out.len() / f.len();
    let t = scoped_par::threads_for(std::mem::size_of_val(out), threads);
    try_for_chunks(out, t, |start, piece| {
        piece.copy_from_slice(&x[start..][..piece.len()]);
        let mut at = 0;
        while at < piece.len() {
            let (plane, i) = ((start + at) / n, (start + at) % n);
            let run = (n - i).min(piece.len() - at);
            complex_row(&mut piece[at..][..run], &f[plane / per * n + i..][..run]);
            at += run;
        }
        Ok(())
    })
}
