//! Selection against a full stable sort (the scalar reference), across sizes, duplicates, NaN.

use super::*;

/// A small deterministic generator (xorshift), so the tests need no RNG dependency.
struct Gen(u64);
impl Gen {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    fn f32(&mut self, levels: u64) -> f32 {
        (self.next() % levels) as f32 * 0.37 - 3.0
    }
}

fn sorted<T: Ordered>(x: &[T]) -> Vec<T> {
    let mut s = x.to_vec();
    s.sort_by(|a, b| cmp(*a, *b));
    s
}

#[test]
fn kth_matches_the_sorted_reference_for_every_rank() {
    let mut g = Gen(7);
    for n in [1usize, 2, 3, 17, 64, 257] {
        let x: Vec<f32> = (0..n).map(|_| g.f32(11)).collect();
        let s = sorted(&x);
        let mut scratch = vec![0f32; n];
        for (k, want) in s.iter().enumerate() {
            assert_eq!(kth(&x, k, &mut scratch).unwrap().to_bits(), want.to_bits());
        }
        assert!(kth(&x, n, &mut scratch).is_err());
    }
}

#[test]
fn nan_sorts_last_and_propagates_through_the_quantiles() {
    let x = [3.0f32, f32::NAN, 1.0, 2.0];
    let mut s = [0f32; 4];
    assert_eq!(kth(&x, 2, &mut s).unwrap(), 3.0);
    assert!(kth(&x, 3, &mut s).unwrap().is_nan());
    assert!(
        quantile_torch(&x, 0.1, QUANTILE_MAX_ELEMS, &mut s)
            .unwrap()
            .is_nan()
    );
    let mut out = [0.0; 2];
    percentile_numpy(&x, &[1.0, 50.0], &mut s, &mut out).unwrap();
    assert!(out.iter().all(|v| v.is_nan()));
    let (lo, hi) = min_max(&x).unwrap();
    assert!(lo.is_nan() && hi.is_nan());
}

/// `torch.quantile` restated on a sorted copy: rank in f32, fused lerp.
fn torch_ref(x: &[f32], q: f64) -> f32 {
    let s = sorted(x);
    let pos = (q as f32) * ((s.len() - 1) as f32);
    let (lo, hi) = (pos.floor() as usize, pos.ceil() as usize);
    quantile::lerp_torch(s[lo], s[hi], pos - pos.floor())
}

#[test]
fn torch_quantile_matches_the_sort_reference() {
    let mut g = Gen(3);
    for n in [1usize, 2, 5, 4096, 10_001] {
        let x: Vec<f32> = (0..n).map(|_| g.f32(1000) * 1.7).collect();
        let mut s = vec![0f32; n];
        for q in [0.0, 0.01, 0.25, 0.5, 0.9, 0.99, 0.995, 1.0] {
            let got = quantile_torch(&x, q, QUANTILE_MAX_ELEMS, &mut s).unwrap();
            assert_eq!(got.to_bits(), torch_ref(&x, q).to_bits(), "n={n} q={q}");
        }
    }
    assert!(quantile_torch::<f32>(&[], 0.5, QUANTILE_MAX_ELEMS, &mut []).is_err());
    assert!(quantile_torch(&[1f32], 1.5, QUANTILE_MAX_ELEMS, &mut [0.0]).is_err());
}

#[test]
fn decimation_keeps_every_step_th_element() {
    let x: Vec<f64> = (0..103).map(|i| i as f64).collect();
    assert_eq!(decimated_len(103, 10), 10); // step 11: 0, 11, ..., 99
    let mut s = vec![0f64; 10];
    assert_eq!(quantile_torch(&x, 1.0, 10, &mut s).unwrap(), 99.0);
}

#[test]
fn numpy_percentile_interpolates_in_float64_from_a_float32_difference() {
    let x = [0.1f32, 0.7, 0.3, 0.9, 0.5];
    let mut s = [0f32; 5];
    let mut out = [0.0; 3];
    percentile_numpy(&x, &[0.0, 37.5, 100.0], &mut s, &mut out).unwrap();
    // virtual = 4 * 0.375 = 1.5: t >= 0.5, so b - (b - a) * (1 - t) with b - a rounded in f32.
    let (a, b) = (0.3f32, 0.5f32);
    let want = b as f64 - ((b - a) as f64) * 0.5;
    assert_eq!(out, [0.1f32 as f64, want, 0.9f32 as f64]);
    // An infinite maximum interpolates with itself: NaN, as NumPy.
    let y = [1.0f32, f32::INFINITY];
    let mut s2 = [0f32; 2];
    let mut o2 = [0.0; 1];
    percentile_numpy(&y, &[100.0], &mut s2, &mut o2).unwrap();
    assert!(o2[0].is_nan());
}

#[test]
fn topk_and_argsort_match_a_stable_sort() {
    let mut g = Gen(11);
    for n in [1usize, 2, 9, 100] {
        let x: Vec<i16> = (0..n).map(|_| (g.next() % 5) as i16 - 2).collect();
        let mut idx = vec![0i64; n];
        argsort_into(&x, &mut idx).unwrap();
        let mut want: Vec<usize> = (0..n).collect();
        want.sort_by(|a, b| x[*a].cmp(&x[*b]));
        assert_eq!(idx, want.iter().map(|&i| i as i64).collect::<Vec<_>>());
        for k in [0, 1, n / 2, n] {
            let (mut v, mut i, mut s) = (vec![0i16; k], vec![0i64; k], vec![0usize; n]);
            topk_into(&x, k, true, &mut v, &mut i, &mut s).unwrap();
            let mut desc: Vec<usize> = (0..n).collect();
            desc.sort_by(|a, b| x[*b].cmp(&x[*a]).then(a.cmp(b)));
            assert_eq!(i, desc[..k].iter().map(|&j| j as i64).collect::<Vec<_>>());
            assert_eq!(v, desc[..k].iter().map(|&j| x[j]).collect::<Vec<_>>());
        }
    }
}

#[test]
fn argsort_keeps_signed_zeros_and_nan_in_input_order() {
    let x = [0.0f32, f32::NAN, -0.0, -1.0, f32::NAN];
    let mut idx = [0i64; 5];
    argsort_into(&x, &mut idx).unwrap();
    assert_eq!(idx, [3, 0, 2, 1, 4]);
}

#[test]
fn empty_and_single_inputs() {
    assert!(min_max::<f32>(&[]).is_err());
    assert_eq!(min_max(&[4u8]).unwrap(), (4, 4));
    let mut idx: [i64; 0] = [];
    argsort_into::<f32>(&[], &mut idx).unwrap();
    assert!(topk_into::<f32>(&[], 1, true, &mut [0.0], &mut [0], &mut []).is_err());
}
