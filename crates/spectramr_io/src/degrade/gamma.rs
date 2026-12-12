//! Core `gamma`'s elementwise map, compiled per instruction set: `sign(x) max(|x|, 1e-6)^g`, a
//! complex `x` as `max(|x|, 1e-6)^g x / max(|x|, 1e-6)` in torch's order.
//!
//! The power of a finite element is `powpos::pow_pos` (float64 `exp(g ln m)`, one rounding), so
//! its value depends on the element alone; an element with a non-finite part keeps the scalar
//! expression with libm's `powf`. `|x|` is `cmag`'s, bitwise `hypotf`.

use super::super::core::error::Result;
use super::super::kernels::math::cmag::magnitude_f32;
use super::super::kernels::math::elementwise::{clamp, mul_real, sign, try_for_chunks};
use super::super::kernels::math::elem::Elem;
use super::super::kernels::math::powpos::pow_pos;
use super::C32;
use multiversion::multiversion;

const EPS: f32 = 1e-6;
const B: usize = 64;

/// The scalar map of one complex element with libm's `powf`.
#[inline(never)]
fn complex_ref(v: C32, g: f32) -> C32 {
    let m = clamp(super::kspace::abs(v), Some(EPS), None);
    mul_real(C32::new(v.re / m, v.im / m), m.powf(g))
}

/// The scalar map of one real element with libm's `powf`.
#[inline(never)]
fn real_ref(v: f32, g: f32) -> f32 {
    sign(v) * clamp(v.abs(), Some(EPS), None).powf(g)
}

fn is_finite_c(v: C32) -> bool {
    v.re.is_finite() && v.im.is_finite()
}

#[multiversion(targets("x86_64+avx512f+avx512vl", "x86_64+avx2+fma"))]
fn complex_block(z: &mut [C32], g: f32) {
    let mut m = [0f32; B];
    let m = &mut m[..z.len()];
    magnitude_f32(z, m);
    let gd = f64::from(g);
    for (v, &a) in z.iter_mut().zip(m.iter()) {
        let a = if a < EPS { EPS } else { a };
        *v = mul_real(C32::new(v.re / a, v.im / a), pow_pos(a, gd)).canon();
    }
}

#[multiversion(targets("x86_64+avx512f+avx512vl", "x86_64+avx2+fma"))]
fn real_block(x: &mut [f32], g: f32) {
    let gd = f64::from(g);
    for v in x.iter_mut() {
        let a = v.abs();
        let a = if a < EPS { EPS } else { a };
        *v = (sign(*v) * pow_pos(a, gd)).canon();
    }
}

/// The map over `z` in blocks of `B`; in a block holding a non-finite element, each element
/// alone (a non-finite one through [`complex_ref`]).
pub(super) fn complex(z: &mut [C32], g: f32, threads: usize) -> Result<()> {
    try_for_chunks(z, threads, |_, piece| {
        for b in piece.chunks_mut(B) {
            if b.iter().all(|&v| is_finite_c(v)) {
                complex_block(b, g);
            } else {
                b.iter_mut().for_each(|v| {
                    *v = if is_finite_c(*v) {
                        let mut one = [*v];
                        complex_block(&mut one, g);
                        one[0]
                    } else {
                        complex_ref(*v, g).canon()
                    }
                });
            }
        }
        Ok(())
    })
}

/// The map over `x`, as [`complex`].
pub(super) fn real(x: &mut [f32], g: f32, threads: usize) -> Result<()> {
    try_for_chunks(x, threads, |_, piece| {
        for b in piece.chunks_mut(B) {
            if b.iter().all(|v| v.is_finite()) {
                real_block(b, g);
            } else {
                b.iter_mut().for_each(|v| {
                    *v = if v.is_finite() {
                        let mut one = [*v];
                        real_block(&mut one, g);
                        one[0]
                    } else {
                        real_ref(*v, g).canon()
                    }
                });
            }
        }
        Ok(())
    })
}
