//! complex64 rows times float32 or complex64 factors, compiled per instruction set, for rows whose
//! inputs are all finite.
//!
//! The products are torch's: a real factor `r` as the complex `(r, 0)` ([`mul_real`]), a complex
//! one as `num_complex`'s `(a c - b d, a d + b c)`. On finite operands every step is one IEEE
//! rounding with no NaN to propagate (an overflow gives the same infinity, `inf - inf` the same
//! default NaN, in any lane order), so these loops return the scalar loop's bits. A row holding a
//! non-finite input is the caller's: it keeps its own scalar loop, so NaN signs never move.

use super::elementwise::mul_real;
use multiversion::multiversion;
use num_complex::Complex;

type C32 = Complex<f32>;

const EXP: u32 = 0x7f80_0000;

/// No infinity or NaN in `v`.
#[multiversion(targets("x86_64+avx512f+avx512vl", "x86_64+avx2+fma"))]
pub fn finite(v: &[f32]) -> bool {
    v.iter()
        .fold(0u32, |a, x| a | u32::from(x.to_bits() & EXP == EXP))
        == 0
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
        bad |= (z.re.to_bits() & EXP == EXP) as u32
            | (z.im.to_bits() & EXP == EXP) as u32
            | (r.to_bits() & EXP == EXP) as u32;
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
