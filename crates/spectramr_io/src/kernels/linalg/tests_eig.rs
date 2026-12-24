use super::eig::eig;
use super::eigh::C64;

/// Values in [-1, 1] from a fixed linear congruential sequence.
fn noise(len: usize, seed: u64) -> Vec<C64> {
    let mut state = seed;
    let mut next = move || {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1);
        (state >> 11) as f64 / (1u64 << 52) as f64 - 1.0
    };
    (0..len).map(|_| C64::new(next(), next())).collect()
}

fn mul(a: &[C64], b: &[C64], n: usize) -> Vec<C64> {
    (0..n * n)
        .map(|x| (0..n).map(|k| a[x / n * n + k] * b[k * n + x % n]).sum())
        .collect()
}

fn norm(a: &[C64]) -> f64 {
    a.iter().map(|z| z.norm_sqr()).sum::<f64>().sqrt()
}

/// Every pair satisfies `A v = w v` and the columns have unit length.
fn check(a: &[C64], n: usize) -> Vec<C64> {
    let (mut w, mut v) = (vec![C64::default(); n], vec![C64::default(); n * n]);
    eig(a, n, &mut w, &mut v).unwrap();
    let av = mul(a, &v, n);
    for j in 0..n {
        let col: Vec<C64> = (0..n).map(|r| v[r * n + j]).collect();
        assert!((norm(&col) - 1.0).abs() < 1e-12);
        let res: Vec<C64> = (0..n).map(|r| av[r * n + j] - w[j] * col[r]).collect();
        assert!(
            norm(&res) <= 1e-11 * norm(a),
            "n={n} j={j}: {}",
            norm(&res) / norm(a)
        );
    }
    w
}

#[test]
fn random_matrices_of_every_size_at_every_scale() {
    for n in [1, 2, 3, 5, 16, 64] {
        for scale in [1e-6, 1.0, 1e6] {
            let a: Vec<C64> = noise(n * n, n as u64).iter().map(|z| z * scale).collect();
            let w = check(&a, n);
            let trace: C64 = (0..n).map(|i| a[i * n + i]).sum();
            assert!((w.iter().sum::<C64>() - trace).norm() <= 1e-10 * norm(&a));
        }
    }
}

#[test]
fn planted_values_on_a_non_normal_matrix_come_back() {
    let n = 6;
    let planted: Vec<C64> = (0..n)
        .map(|k| C64::from_polar(1.0 - 0.1 * k as f64, 0.7 * k as f64))
        .collect();
    // P (D + N) P^-1 with P = I + N', both strictly upper or lower triangular.
    let mut t = vec![C64::default(); n * n];
    (0..n).for_each(|i| t[i * n + i] = planted[i]);
    let mut p = vec![C64::default(); n * n];
    let mut inv = vec![C64::default(); n * n];
    let low = noise(n, 9);
    for i in 0..n {
        p[i * n + i] = C64::new(1.0, 0.0);
        inv[i * n + i] = C64::new(1.0, 0.0);
    }
    // A single elementary matrix has the exact inverse I - l e_i e_0^T.
    for i in 1..n {
        p[i * n] = low[i];
        inv[i * n] = -low[i];
    }
    let a = mul(&mul(&p, &t, n), &inv, n);
    let w = check(&a, n);
    for z in planted {
        let near = w.iter().map(|w| (w - z).norm()).fold(f64::MAX, f64::min);
        assert!(near < 1e-10, "{z} missing: {near}");
    }
}

#[test]
fn rotations_permutations_and_defective_blocks() {
    let c = |re: f64| C64::new(re, 0.0);
    // Real input with a complex pair, and a permutation on which plain shifts cycle.
    let w = check(&[c(0.0), c(-1.0), c(1.0), c(0.0)], 2);
    assert!(
        w.iter()
            .all(|z| z.re.abs() < 1e-12 && (z.im.abs() - 1.0).abs() < 1e-12)
    );
    let mut perm = vec![C64::default(); 25];
    (0..5).for_each(|i| perm[i * 5 + (i + 1) % 5] = c(1.0));
    check(&perm, 5);
    let w = check(&[c(2.0), c(1.0), c(0.0), c(2.0)], 2);
    assert!(w.iter().all(|z| (z - c(2.0)).norm() < 1e-7));
    check(&[C64::default(); 9], 3);
}

#[test]
fn a_non_finite_matrix_is_refused() {
    let a = [C64::new(f64::NAN, 0.0)];
    let (mut w, mut v) = ([C64::default()], [C64::default()]);
    assert!(eig(&a, 1, &mut w, &mut v).is_err());
}
