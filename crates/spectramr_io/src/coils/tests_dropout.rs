use super::super::rng::Stream;
use super::apply::{ZeroRule, mask_covariance, zero_coils_threads};
use super::dropout::*;
use num_complex::Complex;

#[test]
fn transform_keep_given_the_owner_draws() {
    let mut keep = [false; 6];
    dropout_keep_from(2, false, 0, &[], &mut keep).unwrap();
    assert!(keep.iter().all(|&k| k));
    dropout_keep_from(2, true, 3, &[4, 0, 5, 1, 2, 3], &mut keep).unwrap();
    assert_eq!(keep, [true, false, false, false, true, true]);
    assert!(dropout_keep_from(6, true, 3, &[0; 6], &mut keep).is_err());
    assert!(dropout_keep_from(2, true, 6, &[0, 1, 2, 3, 4, 5], &mut keep).is_err());
    assert!(check_dropout(1.0, 2).is_err() && check_dropout(0.5, 0).is_err());
    subset_keep(&[3, 1], &mut keep).unwrap();
    assert_eq!(keep, [false, true, false, true, false, false]);
    assert!(subset_keep(&[1, 1], &mut keep).is_err());
    assert!(subset_keep(&[6], &mut keep).is_err());
    assert!(subset_keep(&[], &mut keep).is_err());
}

#[test]
fn transform_stream_draws_have_the_owner_distribution() {
    let (c, min, p, n) = (8usize, 2usize, 0.3, 30_000u64);
    let s = Stream::from_seed(5);
    let (mut fired, mut counts, mut per_coil) = (0usize, vec![0usize; c + 1], vec![0usize; c]);
    let mut keep = vec![false; c];
    for i in 0..n {
        if dropout_keep_stream(&s, i, p, min, &mut keep).unwrap() {
            fired += 1;
            let k = keep.iter().filter(|&&v| v).count();
            assert!((min..c).contains(&k));
            counts[k] += 1;
            for (a, &b) in per_coil.iter_mut().zip(&keep) {
                *a += usize::from(b);
            }
        } else {
            assert!(keep.iter().all(|&v| v));
        }
    }
    let sd = (n as f64 * p * (1.0 - p)).sqrt();
    assert!(
        (fired as f64 - n as f64 * p).abs() < 4.0 * sd,
        "fired {fired}"
    );
    let each = fired as f64 / (c - min) as f64;
    for &k in &counts[min..c] {
        assert!((k as f64 - each).abs() < 4.0 * each.sqrt(), "{counts:?}");
    }
    let mean = per_coil.iter().sum::<usize>() as f64 / c as f64;
    for &k in &per_coil {
        assert!((k as f64 - mean).abs() < 4.0 * mean.sqrt(), "{per_coil:?}");
    }
}

#[test]
fn d50_draws_are_nested_in_theta() {
    assert_eq!(d50_n_drop(0.0, 0.5, 8).unwrap(), 0);
    assert_eq!(d50_n_drop(1.0, 0.5, 8).unwrap(), 4);
    assert_eq!(d50_n_drop(0.3, 0.5, 5).unwrap(), 1);
    assert_eq!(d50_n_drop(1.0, 0.5, 1).unwrap(), 0);
    assert!(d50_n_drop(0.5, 0.6, 8).is_err() && d50_n_drop(0.5, 0.0, 8).is_err());
    let u = [0.7f32, 0.1, 0.4, 0.9, 0.25];
    let mut dead = [false; 4];
    assert_eq!(d50_dead_from(&u, 2, 10, &mut dead).unwrap(), 2);
    assert_eq!(dead, [false, true, true, false]);
    let s = Stream::from_seed(9);
    let (c, lines, n) = (6usize, 40usize, 12_000u64);
    let (mut per_coil, mut first_sum) = (vec![0usize; c], 0usize);
    for i in 0..n {
        let mut prev = vec![false; c];
        for k in 0..=c / 2 {
            let mut d = vec![false; c];
            let f = d50_dead_stream(&s, i, k, lines, &mut d).unwrap();
            assert!(f < lines);
            assert!(prev.iter().zip(&d).all(|(a, b)| !a || *b), "not nested");
            assert_eq!(d.iter().filter(|&&v| v).count(), k);
            prev = d;
            if k == 1 {
                first_sum += f;
            }
        }
        for (a, &b) in per_coil.iter_mut().zip(&prev) {
            *a += usize::from(b);
        }
    }
    let mean = n as f64 * 3.0 / c as f64;
    assert!(
        per_coil
            .iter()
            .all(|&k| (k as f64 - mean).abs() < 4.0 * mean.sqrt()),
        "{per_coil:?}"
    );
    let m = first_sum as f64 / n as f64;
    assert!(
        (m - (lines - 1) as f64 / 2.0).abs() < 0.5,
        "first line mean {m}"
    );
}

fn cx(re: f32, im: f32) -> Complex<f32> {
    Complex::new(re, im)
}

fn bits(z: &[Complex<f32>]) -> Vec<(u32, u32)> {
    z.iter().map(|v| (v.re.to_bits(), v.im.to_bits())).collect()
}

#[test]
fn the_two_zero_rules_differ_where_the_owners_do() {
    let x = vec![
        cx(f32::INFINITY, 1.0),
        cx(-2.0, -0.0),
        cx(f32::NAN, 2.0),
        cx(-0.0, -0.0),
    ];
    let drop = [false, true];
    let mut m = vec![cx(0.0, 0.0); 4];
    zero_coils_threads(
        Some(&x),
        (1, 2, 2),
        1,
        &drop,
        None,
        ZeroRule::Multiply,
        &mut m,
        1,
    )
    .unwrap();
    assert!(m[0].re.is_infinite() && m[0].im.is_nan());
    assert_eq!(bits(&m[1..2]), bits(&[cx(-2.0, -0.0)]));
    assert!(m[2].re.is_nan() && m[2].im.is_nan());
    assert_eq!(bits(&m[3..]), bits(&[cx(0.0, -0.0)]));
    let mut s = vec![cx(9.0, 9.0); 4];
    zero_coils_threads(
        Some(&x),
        (1, 2, 2),
        1,
        &drop,
        None,
        ZeroRule::Select,
        &mut s,
        1,
    )
    .unwrap();
    assert_eq!(bits(&s[..2]), bits(&x[..2]));
    assert_eq!(bits(&s[2..]), bits(&[cx(0.0, 0.0); 2]));
    zero_coils_threads(
        Some(&x),
        (1, 2, 2),
        1,
        &[false, false],
        None,
        ZeroRule::Multiply,
        &mut m,
        1,
    )
    .unwrap();
    assert_eq!(bits(&m), bits(&x));
}

#[test]
fn zeroing_pairs_regions_samples_and_threads() {
    let (pre, coils, post) = (3usize, 4usize, 70_000usize);
    let mut z = vec![0f32; pre * 2 * coils * post];
    Stream::from_seed(2).fill_normal_f32(0, &mut z).unwrap();
    let drop: Vec<bool> = (0..pre * coils).map(|i| i % 3 == 1).collect();
    let region: Vec<u8> = (0..pre * post).map(|i| u8::from(i % 7 < 3)).collect();
    let mut first = vec![0f32; z.len()];
    for t in [1, 2, 5] {
        let mut out = vec![0f32; z.len()];
        zero_coils_threads(
            Some(&z),
            (pre, coils, post),
            2,
            &drop,
            Some(&region),
            ZeroRule::Select,
            &mut out,
            t,
        )
        .unwrap();
        if t == 1 {
            first.clone_from(&out);
        }
        assert_eq!(out, first);
    }
    for p in 0..pre {
        for ch in 0..2 * coils {
            for q in [0usize, 3, 4, 69_999] {
                let i = (p * 2 * coils + ch) * post + q;
                let gone = drop[p * coils + ch / 2] && region[p * post + q] != 0;
                assert_eq!(first[i], if gone { 0.0 } else { z[i] });
            }
        }
    }
    let cov = vec![cx(1.0, -1.0); 9];
    let mut out = vec![cx(5.0, 5.0); 9];
    mask_covariance(&cov, &[true, false, true], &mut out).unwrap();
    assert_eq!(out[4], cx(0.0, 0.0));
    assert_eq!(out[2], cx(1.0, -1.0));
    assert_eq!(bits(&out[1..2]), bits(&[cx(0.0, 0.0)]));
}

#[test]
fn in_place_zeroing_is_the_same_bytes_as_from_x() {
    let x: Vec<Complex<f32>> = (0..24)
        .map(|i| match i % 7 {
            0 => cx(f32::INFINITY, 1.0),
            3 => cx(f32::NAN, -0.0),
            _ => cx(i as f32 - 9.5, 0.25 * i as f32),
        })
        .collect();
    let drop = [true, false, false, true];
    let region = [1u8, 0, 1];
    for rule in [ZeroRule::Multiply, ZeroRule::Select] {
        for reg in [None, Some(&region[..])] {
            let mut from = vec![cx(0.0, 0.0); x.len()];
            zero_coils_threads(Some(&x), (2, 2, 3), 2, &drop, reg, rule, &mut from, 1).unwrap();
            let mut inplace = x.clone();
            zero_coils_threads(None, (2, 2, 3), 2, &drop, reg, rule, &mut inplace, 1).unwrap();
            assert_eq!(bits(&from), bits(&inplace));
        }
    }
}
