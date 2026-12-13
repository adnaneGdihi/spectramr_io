//! `cmag` and `cscale` against their scalar definitions, bit for bit, on every instruction set
//! the CPU offers (multiversion dispatches the best one; the scalar loops are the definition).

use super::cmag::{magnitude_blocks, magnitude_f32, peak_magnitude};
use super::cscale::{
    complex_const, complex_row, finite, real_const, real_row, real_row_from_finite,
};
use super::elementwise::mul_real;
use super::exact::hypotf;
use super::tests_exact_cases::HYPOT32;
use num_complex::Complex;

type C32 = Complex<f32>;

/// Random parts across magnitudes, with zeros, subnormals, huge values and non-finite values.
fn sample(n: usize, seed: u64) -> Vec<C32> {
    let mut s = seed | 1;
    let mut next = move || {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        s
    };
    let special = [
        0.0,
        -0.0,
        1e-45,
        -3e-40,
        3e38,
        -3.4e38,
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::NAN,
    ];
    let mut part = || {
        let r = next();
        match r % 97 {
            0..=8 => special[(r % 9) as usize],
            _ => f32::from_bits((r >> 16) as u32 & 0x7fff_ffff | ((r & 1) as u32) << 31)
                .clamp(-1e30, 1e30),
        }
    };
    (0..n).map(|_| C32::new(part(), part())).collect()
}

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

fn cbits(v: &[C32]) -> Vec<(u32, u32)> {
    v.iter().map(|z| (z.re.to_bits(), z.im.to_bits())).collect()
}

#[test]
fn magnitude_is_hypotf_bitwise_on_mixed_blocks() {
    for (n, seed) in [(1, 1), (15, 2), (16, 3), (17, 4), (4099, 5), (100_000, 6)] {
        let z = sample(n, seed);
        let want: Vec<f32> = z.iter().map(|z| hypotf(z.re, z.im)).collect();
        for path in [magnitude_f32, magnitude_blocks] {
            let mut got = vec![0f32; n];
            path(&z, &mut got);
            assert_eq!(bits(&got), bits(&want), "n {n}");
        }
    }
}

/// Values whose float64 candidate lies near a float32 midpoint, around every binade boundary.
#[test]
fn magnitude_near_midpoints_and_range_edges() {
    let mut z = Vec::new();
    for e in [-60i32, -50, -1, 0, 1, 23, 49, 50, 51, 60] {
        for k in 0..64u32 {
            let m = f32::from_bits((((127 + e) as u32) << 23) | (k * 0x1_0001));
            // (m, 0) and (3m/5, 4m/5) have |z| = m exactly; (m, m ulp-ish) sits near midpoints
            z.push(C32::new(m, 0.0));
            z.push(C32::new(0.6 * m, 0.8 * m));
            z.push(C32::new(m, m * 2f32.powi(-12)));
            z.push(C32::new(-m, -m * 2f32.powi(-13)));
        }
    }
    z.extend([
        C32::new(0.0, 0.0),
        C32::new(-0.0, 0.0),
        C32::new(1e-45, 0.0),
        C32::new(f32::MAX, f32::MAX),
    ]);
    let mut got = vec![0f32; z.len()];
    magnitude_f32(&z, &mut got);
    let want: Vec<f32> = z.iter().map(|z| hypotf(z.re, z.im)).collect();
    assert_eq!(bits(&got), bits(&want));
}

#[test]
fn magnitude_hard_cases_take_the_exact_path() {
    let z: Vec<C32> = HYPOT32
        .iter()
        .flat_map(|&(a, b, _)| {
            let (a, b) = (f32::from_bits(a), f32::from_bits(b));
            [C32::new(a, b), C32::new(-b, a)]
        })
        .collect();
    let mut got = vec![0f32; z.len()];
    magnitude_f32(&z, &mut got);
    let want: Vec<f32> = z.iter().map(|z| hypotf(z.re, z.im)).collect();
    assert_eq!(bits(&got), bits(&want));
}

#[test]
fn peak_is_nan_when_any_part_is_nan() {
    let mut z = vec![C32::new(3.0, 4.0); 3000];
    assert_eq!(peak_magnitude(&z), Some(5.0));
    z[2500].im = f32::NAN;
    assert!(peak_magnitude(&z).unwrap().is_nan());
    assert_eq!(peak_magnitude(&[]), None);
}

#[test]
fn finite_rows_scale_as_the_scalar_products() {
    let z: Vec<C32> = sample(4096, 9)
        .into_iter()
        .filter(|z| z.re.is_finite() && z.im.is_finite())
        .collect();
    let n = z.len();
    let f: Vec<f32> = (0..n).map(|i| (i as f32 - 900.0) * 0.37).collect();
    let m: Vec<C32> = (0..n).map(|i| C32::new(f[i], -f[(i + 7) % n])).collect();
    assert!(finite(&f));
    let mut a = z.clone();
    real_row(&mut a, &f);
    let mut b = vec![C32::default(); n];
    assert!(real_row_from_finite(&z, &mut b, &f));
    let want: Vec<C32> = z.iter().zip(&f).map(|(&z, &r)| mul_real(z, r)).collect();
    assert_eq!(cbits(&a), cbits(&want));
    assert_eq!(cbits(&b), cbits(&want));
    let mut c = z.clone();
    real_const(&mut c, -0.0);
    let want: Vec<C32> = z.iter().map(|&z| mul_real(z, -0.0)).collect();
    assert_eq!(cbits(&c), cbits(&want));
    let mut d = z.clone();
    complex_row(&mut d, &m);
    let want: Vec<C32> = z.iter().zip(&m).map(|(&z, &m)| z * m).collect();
    assert_eq!(cbits(&d), cbits(&want));
    let mut e = z.clone();
    complex_const(&mut e, m[3]);
    let want: Vec<C32> = z.iter().map(|&z| z * m[3]).collect();
    assert_eq!(cbits(&e), cbits(&want));
}

#[test]
fn fused_row_reports_each_special() {
    let (z, f) = (vec![C32::new(1.5, -2.0); 77], vec![0.5f32; 77]);
    let mut out = vec![C32::default(); 77];
    for v in [f32::INFINITY, f32::NEG_INFINITY, f32::NAN, -f32::NAN] {
        for at in [0, 31, 76] {
            let (mut zr, mut zi, mut fv) = (z.clone(), z.clone(), f.clone());
            zr[at].re = v;
            zi[at].im = v;
            fv[at] = v;
            assert!(!real_row_from_finite(&zr, &mut out, &f));
            assert!(!real_row_from_finite(&zi, &mut out, &f));
            assert!(!real_row_from_finite(&z, &mut out, &fv));
        }
    }
}

#[test]
fn finite_detects_each_special() {
    for v in [f32::INFINITY, f32::NEG_INFINITY, f32::NAN, -f32::NAN] {
        let mut a = vec![1.0f32; 77];
        assert!(finite(&a));
        a[76] = v;
        assert!(!finite(&a));
    }
    assert!(finite(&[f32::MAX, -f32::MAX, 1e-45, -0.0]));
}
