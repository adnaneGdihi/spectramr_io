//! `partial_fourier` is one-sided: `max(round(n pf), n - n // 2)` whole lines from the positive
//! edge through DC, united with the centre patch, asymmetric about DC; the owner's centred block
//! (planted) fails the same check.

use super::family::Family;
use super::lines::{PARTIAL_FOURIER_SIDE, partial_fourier};
use super::rules::{center_patch, py_round};

/// The expected mask: lines `[n - k, n)` along the line axis, united with the centre patch.
fn expected(h: usize, w: usize, rows: bool, pf: f64, cf: f64) -> Vec<u8> {
    let n = if rows { h } else { w };
    let k = (py_round(n as f64 * pf) as usize).max(n - n / 2);
    let mut m = vec![0u8; h * w];
    for (i, v) in m.iter_mut().enumerate() {
        let l = if rows { i / w } else { i % w };
        *v = u8::from(l >= n - k);
    }
    center_patch(&mut m, h, w, cf).unwrap();
    m
}

/// `None` when `m` is the expected union, samples DC and is asymmetric about it.
fn violation(m: &[u8], h: usize, w: usize, rows: bool, pf: f64, cf: f64) -> Option<String> {
    let want = expected(h, w, rows, pf, cf);
    if m != want.as_slice() {
        let (got, exp) = (
            m.iter().filter(|&&v| v != 0).count(),
            want.iter().filter(|&&v| v != 0).count(),
        );
        return Some(format!("{got} bins, want |block u patch| = {exp}"));
    }
    if m[(h / 2) * w + w / 2] == 0 {
        return Some("DC not sampled".into());
    }
    // Asymmetric: some sampled bin's mirror about DC, `2 (n // 2) - i`, is not sampled.
    let mirrored = (0..h * w).filter(|&i| m[i] != 0).all(|i| {
        let (y, x) = (i / w, i % w);
        match ((2 * (h / 2)).checked_sub(y), (2 * (w / 2)).checked_sub(x)) {
            (Some(my), Some(mx)) if my < h && mx < w => m[my * w + mx] != 0,
            _ => false,
        }
    });
    mirrored.then(|| "symmetric about DC".into())
}

#[test]
fn keeps_the_positive_side_through_dc_united_with_the_patch() {
    assert_eq!(PARTIAL_FOURIER_SIDE, "positive");
    for &(h, w, rows) in &[
        (256, 256, false),
        (64, 10, true),
        (33, 40, true),
        (320, 288, false),
    ] {
        for &pf in &[0.5, 0.5625, 0.625, 0.75, 0.875] {
            for &cf in &[0.0, 0.0325, 0.2] {
                let mut m = vec![0u8; h * w];
                partial_fourier(h, w, rows, pf, cf, &mut m).unwrap();
                let v = violation(&m, h, w, rows, pf, cf);
                assert_eq!(v, None, "{h}x{w} rows={rows} pf={pf} cf={cf}");
            }
        }
    }
}

#[test]
fn the_patch_below_the_block_is_united_not_refused() {
    // pf 0.5625 (R = 8) with the owner's default centre 0.0325: the patch reaches below the block.
    let (h, w) = (256, 256);
    let mut m = vec![0u8; h * w];
    partial_fourier(h, w, false, 0.5625, 0.0325, &mut m).unwrap();
    let block = 144 * h;
    let got = m.iter().filter(|&&v| v != 0).count();
    assert!(
        got > block,
        "{got} bins: the patch below column 112 is missing"
    );
    assert_eq!(violation(&m, h, w, false, 0.5625, 0.0325), None);
}

#[test]
fn odd_n_at_half_keeps_dc() {
    // round(16.5) = 16 would miss DC 16; k rounds up to 17, lines [16, 33).
    let mut m = vec![0u8; 33 * 8];
    partial_fourier(33, 8, true, 0.5, 0.0, &mut m).unwrap();
    assert!(m[16 * 8..17 * 8].iter().all(|&v| v != 0));
    assert_eq!(m.iter().filter(|&&v| v != 0).count(), 17 * 8);
}

#[test]
fn only_an_invalid_fraction_raises() {
    for pf in [0.49, 1.01, f64::NAN] {
        assert!(partial_fourier(64, 64, true, pf, 0.0, &mut vec![0u8; 64 * 64]).is_err());
    }
}

#[test]
fn through_the_family_dispatch_too() {
    let f = Family::PartialFourier {
        rows: false,
        pf_fraction: 0.75,
        center_fraction: 0.03,
    };
    let mut m = vec![0u8; 16 * 32];
    f.mask_into(16, 32, &Default::default(), &mut m).unwrap();
    assert_eq!(violation(&m, 16, 32, false, 0.75, 0.03), None);
}

#[test]
fn planted_centred_block_is_rejected() {
    let (h, w, pf) = (256usize, 256usize, 0.75);
    let k = py_round(w as f64 * pf) as usize;
    let s = (w - k) / 2;
    let mut m = vec![0u8; h * w];
    for r in 0..h {
        m[r * w + s..r * w + s + k].fill(1);
    }
    assert!(
        violation(&m, h, w, false, pf, 0.0).is_some(),
        "the owner's centred block must fail"
    );
}
