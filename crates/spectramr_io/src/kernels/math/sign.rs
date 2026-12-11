//! The exact `(-1)^(i+j)` (2-D) or `(-1)^j` (1-D) sign pattern over rows of `w` complex values:
//! what turns a plain DFT of even lengths into the centred one (`mkl::dft`). Negation is exact,
//! so every instruction set gives bitwise the same result.

use multiversion::multiversion;
use num_complex::Complex;
use std::ops::Neg;

/// Negates element `(i, j)` of `buf`, viewed as rows of `w`, where `i * two_d + j + flip` is odd
/// (`i` counted from the start of `buf`, so `buf` must start on an even row when `two_d`).
pub fn alternate<T: Copy + Neg<Output = T>>(
    buf: &mut [Complex<T>],
    w: usize,
    two_d: bool,
    flip: usize,
) {
    for (i, row) in buf.chunks_exact_mut(w).enumerate() {
        let first = (usize::from(two_d) * i + flip + 1) % 2;
        if first == 0 {
            negate_even(row);
        } else {
            negate_odd(row);
        }
    }
}

/// [`alternate`] of `src` written into `dst`, in one pass.
pub fn copy_alternating<T: Copy + Neg<Output = T>>(
    src: &[Complex<T>],
    dst: &mut [Complex<T>],
    w: usize,
    two_d: bool,
    flip: usize,
) {
    for (i, (d, s)) in dst.chunks_exact_mut(w).zip(src.chunks_exact(w)).enumerate() {
        let first = (usize::from(two_d) * i + flip + 1) % 2;
        copy_negating(s, d, first);
    }
}

#[multiversion(targets("x86_64+avx512f+avx512vl", "x86_64+avx2+fma"))]
fn negate_even<T: Copy + Neg<Output = T>>(row: &mut [Complex<T>]) {
    let (pairs, rest) = row.as_chunks_mut::<2>();
    for p in pairs {
        p[0] = Complex::new(-p[0].re, -p[0].im);
    }
    if let Some(z) = rest.first_mut() {
        *z = Complex::new(-z.re, -z.im);
    }
}

#[multiversion(targets("x86_64+avx512f+avx512vl", "x86_64+avx2+fma"))]
fn negate_odd<T: Copy + Neg<Output = T>>(row: &mut [Complex<T>]) {
    let (pairs, _) = row.as_chunks_mut::<2>();
    for p in pairs {
        p[1] = Complex::new(-p[1].re, -p[1].im);
    }
}

#[multiversion(targets("x86_64+avx512f+avx512vl", "x86_64+avx2+fma"))]
fn copy_negating<T: Copy + Neg<Output = T>>(
    src: &[Complex<T>],
    dst: &mut [Complex<T>],
    first: usize,
) {
    let (dp, dr) = dst.as_chunks_mut::<2>();
    let (sp, sr) = src.as_chunks::<2>();
    let neg = |z: Complex<T>| Complex::new(-z.re, -z.im);
    if first == 0 {
        for (d, s) in dp.iter_mut().zip(sp) {
            *d = [neg(s[0]), s[1]];
        }
    } else {
        for (d, s) in dp.iter_mut().zip(sp) {
            *d = [s[0], neg(s[1])];
        }
    }
    if let (Some(d), Some(s)) = (dr.first_mut(), sr.first()) {
        *d = if first == 0 { neg(*s) } else { *s };
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_pattern_is_the_closed_form_and_the_copy_agrees() {
        for (w, two_d, flip) in [
            (4, true, 0),
            (4, true, 1),
            (6, false, 0),
            (5, false, 1),
            (2, true, 1),
        ] {
            let src: Vec<Complex<f32>> = (0..w * 4)
                .map(|k| Complex::new(k as f32 + 1.0, -(k as f32)))
                .collect();
            let mut a = src.clone();
            alternate(&mut a, w, two_d, flip);
            let mut b = vec![Complex::new(0.0, 0.0); src.len()];
            copy_alternating(&src, &mut b, w, two_d, flip);
            for (k, (&x, (&y, &z))) in src.iter().zip(a.iter().zip(&b)).enumerate() {
                let (i, j) = (k / w, k % w);
                let odd = !(usize::from(two_d) * i + j + flip).is_multiple_of(2);
                let want = if odd { -x } else { x };
                assert_eq!((y, z), (want, want), "w={w} 2d={two_d} flip={flip} at {k}");
            }
        }
    }
}
