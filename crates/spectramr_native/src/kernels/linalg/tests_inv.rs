use super::super::super::rng::Stream;
use super::C64;
use super::inv::{invert, invert_batch};

fn random(n: usize, seed: u64) -> Vec<C64> {
    let mut z = vec![0f64; 2 * n * n];
    Stream::from_seed(seed).fill_normal_f64(0, &mut z).unwrap();
    z.as_chunks::<2>()
        .0
        .iter()
        .map(|p| C64::new(p[0], p[1]))
        .collect()
}

fn product(a: &[C64], b: &[C64], n: usize) -> Vec<C64> {
    (0..n * n)
        .map(|i| (0..n).map(|k| a[(i / n) * n + k] * b[k * n + i % n]).sum())
        .collect()
}

#[test]
fn the_inverse_times_the_matrix_is_the_identity() {
    for n in [1, 2, 3, 4, 8] {
        let a = random(n, n as u64);
        let mut inv = vec![C64::default(); n * n];
        invert(&a, n, &mut inv).unwrap();
        for (i, v) in product(&a, &inv, n).iter().enumerate() {
            let want = if i / n == i % n { 1.0 } else { 0.0 };
            assert!(
                crate::kernels::math::exact::cabs(v - C64::new(want, 0.0)) < 1e-12,
                "n={n} entry {i}: {v}"
            );
        }
    }
}

#[test]
fn a_row_swap_is_needed_and_found() {
    let a = [
        C64::new(0.0, 0.0),
        C64::new(2.0, 0.0),
        C64::new(0.0, 1.0),
        C64::new(0.0, 0.0),
    ];
    let mut inv = [C64::default(); 4];
    invert(&a, 2, &mut inv).unwrap();
    let want = [
        C64::new(0.0, 0.0),
        C64::new(0.0, -1.0),
        C64::new(0.5, 0.0),
        C64::new(0.0, 0.0),
    ];
    assert!(
        inv.iter()
            .zip(&want)
            .all(|(g, w)| crate::kernels::math::exact::cabs(g - w) < 1e-15)
    );
}

#[test]
fn a_singular_matrix_raises() {
    let a = [
        C64::new(1.0, 0.0),
        C64::new(2.0, 0.0),
        C64::new(2.0, 0.0),
        C64::new(4.0, 0.0),
    ];
    assert!(invert(&a, 2, &mut [C64::default(); 4]).is_err());
    let nan = [C64::new(f64::NAN, 0.0); 4];
    assert!(invert(&nan, 2, &mut [C64::default(); 4]).is_err());
}

#[test]
fn the_batch_is_the_single_inverse_at_any_thread_count() {
    let n = 3;
    let a = random(n, 9);
    let batch: Vec<C64> = (0..40_000).flat_map(|_| a.clone()).collect();
    let mut one = vec![C64::default(); n * n];
    invert(&a, n, &mut one).unwrap();
    for t in [1, 7] {
        let mut out = vec![C64::default(); batch.len()];
        invert_batch(&batch, n, &mut out, t).unwrap();
        assert!(out.chunks(n * n).all(|m| m == one.as_slice()));
    }
}
