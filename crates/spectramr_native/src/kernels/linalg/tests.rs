use super::super::super::rng::Stream;
use super::gram::gram_threads;
use super::mix::mix_threads;
use super::tests_eigh::hermitian;
use super::zca::zca;
use super::{C64, Planes, PlanesMut};
use num_complex::Complex;

fn data(n: usize, seed: u64) -> Vec<Complex<f32>> {
    let mut z = vec![0f32; 2 * n];
    Stream::from_seed(seed).fill_normal_f32(0, &mut z).unwrap();
    z.as_chunks::<2>()
        .0
        .iter()
        .map(|p| Complex::new(p[0], p[1]))
        .collect()
}

fn pairs_of(x: &[Complex<f32>], pre: usize, c: usize, post: usize) -> Vec<f32> {
    let mut out = vec![0f32; 2 * x.len()];
    for p in 0..pre {
        for k in 0..c {
            for q in 0..post {
                let z = x[(p * c + k) * post + q];
                out[(p * 2 * c + 2 * k) * post + q] = z.re;
                out[(p * 2 * c + 2 * k + 1) * post + q] = z.im;
            }
        }
    }
    out
}

#[test]
fn gram_matches_the_naive_sum_and_ignores_the_thread_count() {
    let (pre, c, post) = (3, 5, 9000);
    let x = data(pre * c * post, 1);
    let cols = 1000..7000;
    let mut want = vec![C64::default(); pre * c * c];
    for p in 0..pre {
        for i in 0..c {
            for j in 0..c {
                let s: C64 = cols
                    .clone()
                    .map(|q| {
                        let (a, b) = (x[(p * c + i) * post + q], x[(p * c + j) * post + q]);
                        C64::new(a.re.into(), a.im.into()) * C64::new(b.re.into(), -f64::from(b.im))
                    })
                    .sum();
                want[(p * c + i) * c + j] = s / cols.len() as f64;
            }
        }
    }
    let mut first = vec![C64::default(); pre * c * c];
    for t in [1, 3, 4, 7] {
        let mut got = vec![C64::default(); pre * c * c];
        let n = gram_threads(
            Planes::Complex(&x),
            (pre, c, post),
            cols.clone(),
            None,
            false,
            &mut got,
            t,
        )
        .unwrap();
        assert_eq!(n, 6000);
        if t == 1 {
            first.clone_from(&got);
        }
        assert_eq!(got, first, "threads {t}");
    }
    let err = first.iter().zip(&want).fold(0f64, |m, (a, b)| {
        m.max(crate::kernels::math::exact::cabs(a - b))
    });
    assert!(err < 1e-12, "{err}");
    let xp = pairs_of(&x, pre, c, post);
    let mut gp = vec![C64::default(); pre * c * c];
    gram_threads(
        Planes::Pairs(&xp),
        (pre, c, post),
        cols,
        None,
        false,
        &mut gp,
        2,
    )
    .unwrap();
    let err = gp.iter().zip(&first).fold(0f64, |m, (a, b)| {
        m.max(crate::kernels::math::exact::cabs(a - b))
    });
    assert!(err < 1e-13, "pairs layout {err}");
}

#[test]
fn gram_masked_and_pooled() {
    let (pre, c, post) = (2, 3, 64);
    let x = data(pre * c * post, 2);
    let mask: Vec<u8> = (0..post).map(|q| u8::from(q % 3 == 0)).collect();
    let mut got = vec![C64::default(); c * c];
    let n = gram_threads(
        Planes::Complex(&x),
        (pre, c, post),
        0..post,
        Some(&mask),
        true,
        &mut got,
        1,
    )
    .unwrap();
    assert_eq!(n, 2 * 22);
    let mut want = C64::default();
    for p in 0..pre {
        for q in (0..post).filter(|q| q % 3 == 0) {
            let (a, b) = (x[p * c * post + q], x[(p * c + 1) * post + q]);
            want += C64::new(a.re.into(), a.im.into()) * C64::new(b.re.into(), -f64::from(b.im));
        }
    }
    assert!(crate::kernels::math::exact::cabs(got[1] - want / 44.0) < 1e-14);
    assert_eq!(got[c], got[1].conj());
    let none = vec![0u8; post];
    gram_threads(
        Planes::Complex(&x),
        (pre, c, post),
        0..post,
        Some(&none),
        true,
        &mut got,
        1,
    )
    .unwrap();
    assert!(got.iter().all(|z| z.re.is_nan()));
}

#[test]
fn mix_matches_the_naive_product_in_both_layouts_and_any_thread_count() {
    let (pre, c, k, post) = (3, 6, 4, 1000);
    let x = data(pre * c * post, 3);
    let m = data(pre * k * c, 4);
    let mut first = vec![Complex::<f32>::default(); pre * k * post];
    for t in [1, 2, 3, 8] {
        let mut y = vec![Complex::<f32>::default(); pre * k * post];
        mix_threads(
            &m,
            true,
            Planes::Complex(&x),
            (pre, c, post),
            k,
            PlanesMut::Complex(&mut y),
            t,
        )
        .unwrap();
        if t == 1 {
            first.clone_from(&y);
        }
        assert_eq!(y, first, "threads {t}");
    }
    let mut worst = 0f64;
    for p in 0..pre {
        for kk in 0..k {
            for q in 0..post {
                let s: C64 = (0..c)
                    .map(|ch| {
                        let (a, b) = (m[(p * k + kk) * c + ch], x[(p * c + ch) * post + q]);
                        C64::new(a.re.into(), a.im.into()) * C64::new(b.re.into(), b.im.into())
                    })
                    .sum();
                let g = first[(p * k + kk) * post + q];
                worst = worst.max(crate::kernels::math::exact::cabs(
                    C64::new(g.re.into(), g.im.into()) - s,
                ));
            }
        }
    }
    assert!(worst < 1e-5, "{worst}");
    let xp = pairs_of(&x, pre, c, post);
    let mut yp = vec![0f32; 2 * pre * k * post];
    mix_threads(
        &m,
        true,
        Planes::Pairs(&xp),
        (pre, c, post),
        k,
        PlanesMut::Pairs(&mut yp),
        3,
    )
    .unwrap();
    assert_eq!(yp, pairs_of(&first, pre, k, post));
    let bad = mix_threads(
        &m,
        false,
        Planes::Complex(&x),
        (pre, c, post),
        k,
        PlanesMut::Complex(&mut first),
        1,
    );
    assert!(bad.is_err());
}

#[test]
fn zca_whitens_and_unwhitens() {
    let n = 6;
    let cov = hermitian(n, n, 0.5, 11);
    let z = zca(&cov, n, None, f64::EPSILON, 1e6).unwrap();
    let mul = |a: &[C64], b: &[C64]| -> Vec<C64> {
        (0..n * n)
            .map(|t| (0..n).map(|s| a[(t / n) * n + s] * b[s * n + t % n]).sum())
            .collect()
    };
    let wsw = mul(&mul(&z.whiten, &cov), &z.whiten);
    let uu = mul(&z.unwhiten, &z.unwhiten);
    for t in 0..n * n {
        let eye = if t / n == t % n { 1.0 } else { 0.0 };
        assert!(crate::kernels::math::exact::cabs(wsw[t] - eye) < 1e-12);
        assert!(crate::kernels::math::exact::cabs(uu[t] - cov[t]) < 1e-12);
    }
    assert!(z.condition > 1.0 && z.kept == n);
}

#[test]
fn zca_of_a_kept_block_is_embedded() {
    let n = 5;
    let cov = hermitian(n, n, 0.5, 12);
    let keep = [true, false, true, true, false];
    let z = zca(&cov, n, Some(&keep), f64::EPSILON, 1e6).unwrap();
    let idx = [0usize, 2, 3];
    let cv = &cov;
    let block: Vec<C64> = idx
        .iter()
        .flat_map(|&i| idx.iter().map(move |&j| cv[i * n + j]))
        .collect();
    let b = zca(&block, 3, None, f64::EPSILON, 1e6).unwrap();
    assert_eq!(z.kept, 3);
    for (a, &i) in idx.iter().enumerate() {
        for (c, &j) in idx.iter().enumerate() {
            assert_eq!(z.whiten[i * n + j], b.whiten[a * 3 + c]);
        }
    }
    for t in 0..n * n {
        if !keep[t / n] || !keep[t % n] {
            assert_eq!(z.whiten[t], C64::default());
            assert_eq!(z.unwhiten[t], C64::default());
        }
    }
}

#[test]
fn zca_refuses_what_the_owner_refuses() {
    let n = 4;
    let mut asym = hermitian(n, n, 0.5, 13);
    asym[1] += C64::new(0.1, 0.0);
    assert!(
        zca(&asym, n, None, f32::EPSILON.into(), 1e6)
            .unwrap_err()
            .to_string()
            .contains("not Hermitian")
    );
    let singular = hermitian(n, 2, 0.0, 14);
    let e = zca(&singular, n, None, f64::EPSILON, 1e6)
        .unwrap_err()
        .to_string();
    assert!(
        e.contains("positive definite") || e.contains("condition number"),
        "{e}"
    );
    let mut ill = vec![C64::default(); n * n];
    for i in 0..n {
        ill[i * n + i] = C64::new(if i == 0 { 1e-7 } else { 1.0 }, 0.0);
    }
    assert!(
        zca(&ill, n, None, f64::EPSILON, 1e6)
            .unwrap_err()
            .to_string()
            .contains("condition number")
    );
    let mut nan = hermitian(n, n, 0.5, 15);
    nan[5] = C64::new(f64::NAN, 0.0);
    assert!(zca(&nan, n, None, f64::EPSILON, 1e6).is_err());
    let one = zca(&[C64::new(4.0, 0.0)], 1, None, f64::EPSILON, 1e6).unwrap();
    assert_eq!(one.whiten[0], C64::new(0.5, 0.0));
}
