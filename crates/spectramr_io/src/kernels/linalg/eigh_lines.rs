//! The inner loops of `eigh.rs` along contiguous lines: a sum over `j` runs for every row at once,
//! each row adding its terms in the order a loop of its own would, so no bit depends on the width.

use super::C64;
use multiversion::multiversion;

/// `acc += x s` per element, `x` conjugated when `conj`.
#[multiversion(targets("x86_64+avx512f+avx512vl", "x86_64+avx2+fma"))]
pub fn add(acc: &mut [C64], x: &[C64], s: C64, conj: bool) {
    let sign = if conj { -1.0 } else { 1.0 };
    for (a, x) in acc.iter_mut().zip(x) {
        let im = x.im * sign;
        a.re += x.re * s.re - im * s.im;
        a.im += x.re * s.im + im * s.re;
    }
}

/// `x -= t conj(s)` per element.
#[multiversion(targets("x86_64+avx512f+avx512vl", "x86_64+avx2+fma"))]
pub fn reflect(x: &mut [C64], t: &[C64], s: C64) {
    for (x, t) in x.iter_mut().zip(t) {
        x.re -= t.re * s.re + t.im * s.im;
        x.im -= t.im * s.re - t.re * s.im;
    }
}

/// `x_j -= u_i conj(p_j) + p_i conj(u_j)`.
#[multiversion(targets("x86_64+avx512f+avx512vl", "x86_64+avx2+fma"))]
pub fn rank_two(x: &mut [C64], (ui, pi): (C64, C64), p: &[C64], u: &[C64]) {
    for ((x, p), u) in x.iter_mut().zip(p).zip(u) {
        x.re -= (ui.re * p.re + ui.im * p.im) + (pi.re * u.re + pi.im * u.im);
        x.im -= (ui.im * p.re - ui.re * p.im) + (pi.im * u.re - pi.re * u.im);
    }
}

/// `(a, b) = (a c - b s, a s + b c)`.
#[multiversion(targets("x86_64+avx512f+avx512vl", "x86_64+avx2+fma"))]
pub fn rotate(a: &mut [C64], b: &mut [C64], (c, s): (f64, f64)) {
    for (a, b) in a.iter_mut().zip(b) {
        let (x, y) = (*a, *b);
        *b = C64::new(x.re * s + y.re * c, x.im * s + y.im * c);
        *a = C64::new(x.re * c - y.re * s, x.im * c - y.im * s);
    }
}
