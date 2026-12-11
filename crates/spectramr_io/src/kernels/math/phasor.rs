//! The unit phasor `polar(1, angle(z))` of complex64 `z`, and the in-phase add `z + d u(z)` the
//! magnetisation-preparation residuals use (`degrade/transmit_prep.rs`).
//!
//! `cos(atan2(im, re))` is `re / |z|` exactly, so a finite non-zero `z` takes `re / |z|`,
//! `im / |z|` with `|z|` the float64 `sqrt(re^2 + im^2)` (never overflows from float32), each
//! quotient rounded once: within 1 ulp of the exact phasor where the `atan2`/`sin_cos` chain is
//! within a few. A zero, infinite or NaN `z` takes that chain (`atan2(±0, -0) = ±π`,
//! `atan2(inf, x) = π / 2`, NaN propagates), so the special values are the owner's. SIMD: the
//! finite path is compiled per instruction set (`multiversion`, packed float64 `sqrt`/`div`); the
//! special values are a scalar fix-up pass over the flagged elements.

use super::elementwise::{add_alpha, mul_real};
use multiversion::multiversion;
use num_complex::Complex;

type C32 = Complex<f32>;

/// The `atan2`/`sin_cos` phasor (the owner's chain), for the special values.
#[inline(never)]
pub fn phasor_by_angle(z: C32) -> C32 {
    let (s, c) = z.im.atan2(z.re).sin_cos();
    C32::new(c, s)
}

/// `z / |z|` in float64 and whether it is the phasor (`z` finite and non-zero).
#[inline(always)]
fn phasor_fast(z: C32) -> (C32, bool) {
    let (re, im) = (f64::from(z.re), f64::from(z.im));
    let m = (re * re + im * im).sqrt();
    let ok = m > 0.0 && m < f64::INFINITY;
    let inv = if ok { m } else { 1.0 };
    (C32::new((re / inv) as f32, (im / inv) as f32), ok)
}

/// `polar(1, angle(z))`: `(1, 0)` at `+0`, as torch's `angle` then `polar`.
pub fn unit_phasor(z: C32) -> C32 {
    match phasor_fast(z) {
        (u, true) => u,
        _ => phasor_by_angle(z),
    }
}

#[multiversion(targets("x86_64+avx512f+avx512vl", "x86_64+avx2+fma"))]
fn add_fast(z: &mut [C32], d: &[f32]) -> bool {
    let mut all = true;
    for (v, &d) in z.iter_mut().zip(d) {
        let (u, ok) = phasor_fast(*v);
        all &= ok;
        if ok {
            *v = add_alpha(*v, mul_real(u, d));
        }
    }
    all
}

/// `z += d polar(1, angle(z))` elementwise (torch's complex add `a + alpha b`), `d` one real per
/// element of `z`.
pub fn add_in_phase(z: &mut [C32], d: &[f32]) {
    debug_assert_eq!(z.len(), d.len());
    if add_fast(z, d) {
        return;
    }
    for (v, &d) in z.iter_mut().zip(d) {
        if !phasor_fast(*v).1 {
            *v = add_alpha(*v, mul_real(phasor_by_angle(*v), d));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ulp(a: f32, b: f32) -> u32 {
        let k = |v: f32| {
            let i = v.to_bits() as i32;
            if i < 0 { i32::MIN - i } else { i }
        };
        (k(a) as i64 - k(b) as i64).unsigned_abs() as u32
    }

    #[test]
    fn matches_the_angle_chain_within_a_few_ulp() {
        let mut s = 0x9e3779b97f4a7c15u64;
        let mut next = || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            ((s >> 40) as f32 / (1u64 << 24) as f32 - 0.5) * 8.0
        };
        let mut worst = 0;
        for _ in 0..200_000 {
            let z = C32::new(next(), next());
            let (a, b) = (unit_phasor(z), phasor_by_angle(z));
            // Near an axis a component is tiny and its ulp meaningless; compare on |u| = 1's scale.
            assert!((a - b).norm() < 4e-7, "{z} {a} {b}");
            worst = worst.max(ulp(a.re, b.re).min(ulp(a.im, b.im)));
        }
        assert!(worst <= 4, "worst {worst} ulp");
    }

    #[test]
    fn special_values_take_the_owner_chain() {
        let inf = f32::INFINITY;
        for z in [
            C32::new(0.0, 0.0),
            C32::new(-0.0, 0.0),
            C32::new(0.0, -0.0),
            C32::new(-0.0, -0.0),
            C32::new(inf, 1.0),
            C32::new(1.0, -inf),
        ] {
            let (a, b) = (unit_phasor(z), phasor_by_angle(z));
            assert_eq!(
                (a.re.to_bits(), a.im.to_bits()),
                (b.re.to_bits(), b.im.to_bits())
            );
        }
        let mut z = [
            C32::new(f32::NAN, 1.0),
            C32::new(-0.0, 0.0),
            C32::new(3.0, 4.0),
        ];
        add_in_phase(&mut z, &[1.0, 2.0, 5.0]);
        assert!(z[0].re.is_nan());
        assert_eq!(z[1].re, -2.0);
        assert!((z[2] - C32::new(6.0, 8.0)).norm() < 1e-5);
    }
}
