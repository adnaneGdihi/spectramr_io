//! `sin` and `cos` of a float32, computed in this crate by the same float64 operations the
//! device runs (`backend/cuda/runtime/sincos.cu`), so host and device agree bitwise where the
//! host libm's `sinf`/`cosf` and CUDA's differ by an ulp on about a fifth of arguments.
//!
//! `x` (exact in float64) is reduced by `k = rint(x 2/π)` with fdlibm's three-part `π/2`
//! (`k` below 2^20 keeps every `k * part` exact), then fdlibm's `__kernel_sin` / `__kernel_cos`
//! run on `r` in `[-π/4, π/4]`, each within one float64 ulp; the quadrant `k mod 4` picks and
//! signs them, and the float64 result is rounded once to float32. That is the correctly rounded
//! value except where the float64 result lies within its own error of a float32 midpoint.
//! `|x| >= 2^19` takes the float64 libm on each side, which then need not agree. Non-finite `x`
//! gives the canonical NaN for both. `sincos_f64` is the same reduction on a float64 argument
//! (the smooth fields' angle-addition terms), unrounded; it is within a few float64 ulp there.

const LIMIT: f32 = 524_288.0;
const TWO_OVER_PI: f64 = std::f64::consts::FRAC_2_PI;
// pi/2's first 33 bits (fdlibm `pio2_1`).
const PIO2_1: f64 = f64::from_bits(0x3ff9_21fb_5440_0000);
const PIO2_2: f64 = 6.077100506303966e-11;
const PIO2_2T: f64 = 2.0222662487959506e-21;
const S: [f64; 6] = [
    -0.16666666666666632,
    0.00833333333332249,
    -0.0001984126982985795,
    2.7557313707070068e-6,
    -2.5050760253406863e-8,
    1.58969099521155e-10,
];
const C: [f64; 6] = [
    0.0416666666666666,
    -0.001388888888887411,
    2.480158728947673e-5,
    -2.7557314351390663e-7,
    2.087572321298175e-9,
    -1.1359647557788195e-11,
];

/// fdlibm `__kernel_sin(r, 0, 0)`, the operations in their order.
#[inline]
fn k_sin(r: f64) -> f64 {
    let z = r * r;
    let v = z * r;
    let p = S[1] + z * (S[2] + z * (S[3] + z * (S[4] + z * S[5])));
    r + v * (S[0] + z * p)
}

/// fdlibm `__kernel_cos(r, 0)`, the operations in their order.
#[inline]
fn k_cos(r: f64) -> f64 {
    let z = r * r;
    let p = z * (C[0] + z * (C[1] + z * (C[2] + z * (C[3] + z * (C[4] + z * C[5])))));
    let hz = 0.5 * z;
    let w = 1.0 - hz;
    w + (((1.0 - w) - hz) + z * p)
}

/// `(sin x, cos x)`.
pub fn sincos_f32(x: f32) -> (f32, f32) {
    let (s, c) = sincos_f64(f64::from(x));
    (s as f32, c as f32)
}

/// `(sin d, cos d)` in float64 by the same operations; `sincos_f32` rounds it once.
pub fn sincos_f64(d: f64) -> (f64, f64) {
    if !d.is_finite() {
        return (f64::NAN, f64::NAN);
    }
    if d == 0.0 {
        return (d, 1.0);
    }
    if d.abs() >= f64::from(LIMIT) {
        return (d.sin(), d.cos());
    }
    let k = (d * TWO_OVER_PI).round_ties_even();
    let r = ((d - k * PIO2_1) - k * PIO2_2) - k * PIO2_2T;
    let (s, c) = (k_sin(r), k_cos(r));
    match (k as i64) & 3 {
        0 => (s, c),
        1 => (c, -s),
        2 => (-s, -c),
        _ => (-c, s),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ulps(a: f32, b: f32) -> u32 {
        (a.to_bits() as i32).abs_diff(b.to_bits() as i32)
    }

    #[test]
    fn within_one_ulp_of_the_float64_truth_and_mostly_on_it() {
        let (mut off, n) = (0usize, 200_001);
        for i in 0..n {
            let x = -40.0 + 80.0 * i as f32 / (n - 1) as f32;
            let (s, c) = sincos_f32(x);
            let (ts, tc) = (f64::from(x).sin() as f32, f64::from(x).cos() as f32);
            assert!(ulps(s, ts) <= 1 && ulps(c, tc) <= 1, "{x}");
            off += usize::from(s != ts) + usize::from(c != tc);
        }
        assert!(off < n / 10_000, "{off} of {}", 2 * n);
    }

    #[test]
    fn exact_points_and_non_finite() {
        assert_eq!(sincos_f32(0.0), (0.0, 1.0));
        assert_eq!(sincos_f32(-0.0).0.to_bits(), (-0.0f32).to_bits());
        for x in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let (s, c) = sincos_f32(x);
            assert_eq!((s.to_bits(), c.to_bits()), (0x7fc0_0000, 0x7fc0_0000));
        }
    }
}
