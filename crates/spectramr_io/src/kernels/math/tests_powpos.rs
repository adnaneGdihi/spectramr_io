//! `powpos` against float64 `powf` rounded to float32 (correctly rounded but for a midpoint tie,
//! which float64 resolves): within 1 ulp everywhere, equal on all but a tiny share.

use super::powpos::pow_pos;

fn ulps(a: f32, b: f32) -> u32 {
    (a.to_bits() as i64 - b.to_bits() as i64).unsigned_abs() as u32
}

#[test]
fn pow_pos_is_within_one_ulp_of_the_rounded_double_power() {
    let mut s = 0x9e37_79b9_7f4a_7c15u64;
    let (mut differ, mut n) = (0, 0);
    for g in [0.6f32, 0.83, 1.0, 1.17, 1.4, 2.0, -0.5] {
        for _ in 0..200_000 {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            let m = f32::from_bits((s >> 33) as u32 & 0x7f7f_ffff).max(1e-6);
            let want = f64::from(m).powf(f64::from(g)) as f32;
            let got = pow_pos(m, f64::from(g));
            if want.is_finite() {
                assert!(ulps(got, want) <= 1, "m {m:e} g {g}: {got:e} vs {want:e}");
                differ += usize::from(got != want);
            } else {
                assert_eq!(got, want);
            }
            n += 1;
        }
    }
    assert!(differ * 100_000 < n, "{differ} of {n} differ");
}

#[test]
fn pow_pos_exact_cases() {
    assert_eq!(pow_pos(1.0, 1.4), 1.0);
    assert_eq!(pow_pos(4.0, 0.5), 2.0);
    assert_eq!(pow_pos(2.0, 10.0), 1024.0);
    assert_eq!(pow_pos(1e-6, 1.0), 1e-6);
}
