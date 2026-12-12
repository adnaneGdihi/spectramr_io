//! `partial_fourier` is one-sided: `round(n pf)` whole lines from the positive edge through DC,
//! asymmetric about DC, and the owner's centred block (planted) fails the same check.

use super::family::Family;
use super::lines::{PARTIAL_FOURIER_SIDE, partial_fourier};
use super::rules::py_round;

/// The sampled line indices of an `(h, w)` mask, `rows` as the family's `line_axis`.
fn sampled(m: &[u8], h: usize, w: usize, rows: bool) -> Vec<usize> {
    let n = if rows { h } else { w };
    (0..n)
        .filter(|&l| {
            if rows {
                m[l * w..(l + 1) * w].iter().all(|&v| v != 0)
            } else {
                (0..h).all(|r| m[r * w + l] != 0)
            }
        })
        .collect()
}

/// `None` when the mask is `k` whole lines `[n - k, n)` with DC kept and no bin outside them.
fn violation(m: &[u8], h: usize, w: usize, rows: bool, pf: f64) -> Option<String> {
    let n = if rows { h } else { w };
    let k = py_round(n as f64 * pf) as usize;
    let lines = sampled(m, h, w, rows);
    let bins = m.iter().filter(|&&v| v != 0).count();
    let want: Vec<usize> = (n - k..n).collect();
    if lines != want || bins != k * (h * w / n) {
        return Some(format!(
            "lines {lines:?}, {bins} bins; want [{}, {n})",
            n - k
        ));
    }
    // Asymmetric: some kept line's mirror about DC, `2 (n // 2) - l`, is not kept.
    let mirrored = lines.iter().all(|&l| {
        (2 * (n / 2))
            .checked_sub(l)
            .is_some_and(|m| lines.contains(&m))
    });
    (!lines.contains(&(n / 2)) || mirrored).then(|| "symmetric or misses DC".into())
}

#[test]
fn keeps_the_positive_side_through_dc_with_the_owner_count() {
    assert_eq!(PARTIAL_FOURIER_SIDE, "positive");
    for &(h, w, rows) in &[
        (256, 256, false),
        (64, 10, true),
        (33, 40, true),
        (320, 288, false),
    ] {
        for &pf in &[0.5625, 0.625, 0.75, 0.875] {
            let mut m = vec![0u8; h * w];
            partial_fourier(h, w, rows, pf, 0.0325, &mut m).unwrap();
            assert_eq!(
                violation(&m, h, w, rows, pf),
                None,
                "{h}x{w} rows={rows} pf={pf}"
            );
        }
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
    assert_eq!(violation(&m, 16, 32, false, 0.75), None);
}

#[test]
fn refuses_what_cannot_be_one_sided() {
    let mut m = vec![0u8; 33 * 8];
    // round(16.5) = 16 lines [17, 33) misses DC 16.
    assert!(partial_fourier(33, 8, true, 0.5, 0.0, &mut m).is_err());
    // A centre patch wider than the overlap below DC.
    assert!(partial_fourier(64, 64, true, 0.5, 0.2, &mut vec![0u8; 64 * 64]).is_err());
    for pf in [0.49, 1.01, f64::NAN] {
        assert!(partial_fourier(64, 64, true, pf, 0.0, &mut vec![0u8; 64 * 64]).is_err());
    }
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
        violation(&m, h, w, false, pf).is_some(),
        "the owner's centred block must fail"
    );
}
