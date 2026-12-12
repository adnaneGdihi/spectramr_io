//! Arithmetic kernels: scalar references across chunk boundaries, bitwise thread independence.

use super::elementwise::{CHUNK, Unary, magnitude_threads, unary_threads};
use super::reduce::{BLOCK, Ddof, max, mean, mean_complex, min, rss_threads, std, sum, sum_f64};
use num_complex::Complex;

const THREADS: [usize; 5] = [1, 2, 3, 4, 7];

/// Deterministic values spanning several decades, signs and a ragged tail.
fn data(n: usize) -> Vec<f32> {
    let mut s = 0x2545_f491_4f6c_dd1du64;
    (0..n)
        .map(|_| {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            let u = (s >> 40) as f32 / (1u64 << 24) as f32;
            (u - 0.4) * 10f32.powi((s % 7) as i32 - 3)
        })
        .collect()
}

#[test]
fn elementwise_matches_the_scalar_definition_across_chunks_at_every_thread_count() {
    let x = data(CHUNK * 3 + 17);
    type Case = (Unary, fn(f32) -> f32);
    let ops: [Case; 7] = [
        (Unary::Abs, f32::abs),
        (Unary::Sqrt, f32::sqrt),
        (Unary::Exp, f32::exp),
        (Unary::Log1p, super::exact::log1pf),
        (
            Unary::ScaleOffset {
                scale: 1.37,
                offset: -0.21,
            },
            |v| v * 1.37f32 + -0.21f32,
        ),
        (Unary::Pow { p: 2.0 }, |v| v * v),
        (Unary::Pow { p: 0.7 }, |v| v.powf(0.7)),
    ];
    for (op, f) in ops {
        let want: Vec<u32> = x
            .iter()
            .map(|&v| super::canon::canon(f(v)).to_bits())
            .collect();
        for t in THREADS {
            let mut got = vec![0f32; x.len()];
            unary_threads(op, &x, &mut got, t).unwrap();
            let bits: Vec<u32> = got.iter().map(|v| v.to_bits()).collect();
            assert_eq!(bits, want, "{op:?} t={t}");
        }
    }
}

#[test]
fn clamp_sign_and_nan_to_num_keep_torchs_special_cases() {
    let x = [
        f32::NAN,
        -0.0,
        0.0,
        -3.0,
        2.0,
        f32::INFINITY,
        f32::NEG_INFINITY,
    ];
    let mut o = [0f32; 7];
    unary_threads(
        Unary::Clamp {
            lo: Some(-1.0),
            hi: Some(0.5),
        },
        &x,
        &mut o,
        1,
    )
    .unwrap();
    assert!(o[0].is_nan() && o[3] == -1.0 && o[4] == 0.5 && o[6] == -1.0);
    unary_threads(
        Unary::Clamp {
            lo: Some(1.0),
            hi: Some(0.0),
        },
        &x[1..],
        &mut o[1..],
        1,
    )
    .unwrap();
    assert!(o[1..].iter().all(|&v| v == 0.0)); // lo > hi: hi everywhere
    unary_threads(Unary::Sign, &x, &mut o, 1).unwrap();
    assert_eq!(
        o.map(f32::to_bits),
        [0.0, 0.0, 0.0, -1.0, 1.0, 1.0, -1.0].map(f32::to_bits)
    );
    unary_threads(
        Unary::NanToNum {
            nan: 0.0,
            posinf: None,
            neginf: None,
        },
        &x,
        &mut o,
        1,
    )
    .unwrap();
    assert_eq!((o[0], o[5], o[6]), (0.0, f32::MAX, f32::MIN));
    assert!(
        Unary::parse("pow", None, None, None).is_err()
            && Unary::parse("cos", None, None, None).is_err()
    );
}

#[test]
fn magnitude_is_hypot_with_its_special_cases() {
    let z = [
        Complex::new(3e30f32, 4e30),
        Complex::new(f32::INFINITY, f32::NAN),
        Complex::new(f32::NAN, 1.0),
    ];
    let mut o = [0f32; 3];
    magnitude_threads(&z, &mut o, 1).unwrap();
    assert_eq!(o[0], 5e30); // no overflow in the squares
    assert_eq!(o[1], f32::INFINITY);
    assert!(o[2].is_nan());
    let big: Vec<Complex<f32>> = data(2 * CHUNK + 5)
        .chunks(1)
        .map(|c| Complex::new(c[0], c[0] * 0.3))
        .collect();
    let want: Vec<u32> = big
        .iter()
        .map(|c| super::exact::hypotf(c.re, c.im).to_bits())
        .collect();
    for t in THREADS {
        let mut got = vec![0f32; big.len()];
        magnitude_threads(&big, &mut got, t).unwrap();
        assert_eq!(
            got.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            want,
            "t={t}"
        );
    }
}

#[test]
fn sums_are_exact_on_integers_and_bitwise_across_thread_counts() {
    let ints: Vec<f32> = (0..BLOCK * 5 + 3)
        .map(|i| (i % 1000) as f32 - 500.0)
        .collect();
    let exact: f64 = ints.iter().map(|&v| f64::from(v)).sum();
    assert_eq!(sum_f64(&ints, 3).unwrap(), exact);
    let x = data(BLOCK * 37 + 11);
    let one = (
        sum(&x, 1).unwrap(),
        mean(&x, 1).unwrap(),
        std(&x, Ddof::Unbiased, 1).unwrap(),
    );
    for t in THREADS {
        let got = (
            sum(&x, t).unwrap(),
            mean(&x, t).unwrap(),
            std(&x, Ddof::Unbiased, t).unwrap(),
        );
        assert_eq!(
            (got.0.to_bits(), got.1.to_bits(), got.2.to_bits()),
            (one.0.to_bits(), one.1.to_bits(), one.2.to_bits())
        );
    }
    // Against an independent reference: compensated float64 sums.
    let n = x.len() as f64;
    let m: f64 = x.iter().map(|&v| f64::from(v)).sum::<f64>() / n;
    let ss: f64 = x.iter().map(|&v| (f64::from(v) - m).powi(2)).sum();
    assert!((f64::from(one.1) - m).abs() <= 1e-6 * m.abs().max(1e-3));
    assert!((f64::from(one.2) - (ss / (n - 1.0)).sqrt()).abs() <= 1e-6 * f64::from(one.2));
    let pop = std(&x, Ddof::Population, 1).unwrap();
    assert!((f64::from(pop) - (ss / n).sqrt()).abs() <= 1e-6 * f64::from(pop));
}

#[test]
fn reduction_edge_cases_follow_torch() {
    let e: [f32; 0] = [];
    assert_eq!(sum(&e, 1).unwrap(), 0.0);
    assert!(mean(&e, 1).unwrap().is_nan());
    assert!(std(&[1.0f32], Ddof::Unbiased, 1).unwrap().is_nan());
    assert_eq!(std(&[1.0f32], Ddof::Population, 1).unwrap(), 0.0);
    assert!(min(&e, 1).is_err() && max(&e, 1).is_err());
    let mut x = data(BLOCK * 3);
    let (lo, hi) = x
        .iter()
        .fold((f32::MAX, f32::MIN), |(a, b), &v| (a.min(v), b.max(v)));
    for t in THREADS {
        assert_eq!((min(&x, t).unwrap(), max(&x, t).unwrap()), (lo, hi));
    }
    x[BLOCK * 2 + 7] = f32::NAN;
    assert!(min(&x, 2).unwrap().is_nan() && max(&x, 3).unwrap().is_nan());
}

#[test]
fn rss_sums_coils_in_order_and_is_thread_independent() {
    let (pre, c, post) = (3, 5, CHUNK + 333);
    let v = data(pre * c * post * 2);
    let z: Vec<Complex<f32>> = v
        .as_chunks::<2>()
        .0
        .iter()
        .map(|p| Complex::new(p[0], p[1]))
        .collect();
    let mut want = vec![0f32; pre * post];
    for p in 0..pre {
        for q in 0..post {
            let mut acc = 0f32;
            for k in 0..c {
                let w = z[(p * c + k) * post + q];
                let m = super::exact::hypotf(w.re, w.im);
                acc += m * m;
            }
            want[p * post + q] = acc.sqrt();
        }
    }
    for t in THREADS {
        let mut got = vec![0f32; pre * post];
        rss_threads(&z, &[pre, c, post], 1, &mut got, t).unwrap();
        assert_eq!(
            got.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
            want.iter().map(|x| x.to_bits()).collect::<Vec<_>>()
        );
    }
    let mut out = vec![0f32; 4];
    assert!(rss_threads(&z[..8], &[2, 4], 2, &mut out, 1).is_err());
    assert!(rss_threads(&z[..8], &[2, 4], 1, &mut out[..3], 1).is_err());
    assert!(rss_threads(&z[..8], &[usize::MAX, 4], 1, &mut out, 1).is_err());
}

#[test]
fn complex_mean_is_the_real_mean_of_each_part_at_every_thread_count() {
    let re = data(BLOCK * 3 + 11);
    let im: Vec<f32> = re.iter().rev().map(|v| -v).collect();
    let z: Vec<Complex<f32>> = re
        .iter()
        .zip(&im)
        .map(|(&a, &b)| Complex::new(a, b))
        .collect();
    let want = (mean(&re, 1).unwrap(), mean(&im, 1).unwrap());
    for t in THREADS {
        let m = mean_complex(&z, t).unwrap();
        assert_eq!(
            (m.re.to_bits(), m.im.to_bits()),
            (want.0.to_bits(), want.1.to_bits())
        );
    }
}
