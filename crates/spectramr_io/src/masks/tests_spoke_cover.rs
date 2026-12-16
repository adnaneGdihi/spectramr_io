//! `spoke_cover` against the owner's per-cell rule it replaces, kept here as the oracle.

use super::super::core::error::{Error, Result};
use super::super::core::scoped_par::try_for_each_run;
use super::spoke_cover::spoke_cover;

/// `(first, coverage)` of the owner's golden-angle spoke cover: each cell's first spoke by a scan
/// over every spoke, and the covered share after each spoke count.
fn owner_cover(h: usize, w: usize, phi0: f64, threads: usize) -> Result<(Vec<u32>, Vec<f32>)> {
    let golden = std::f64::consts::PI * (3.0 - 5f64.sqrt());
    let corner = ((h * h + w * w) as f64).sqrt() / 2.0;
    let n_cap = ((std::f64::consts::TAU * corner).ceil() as usize).max(8);
    let trig: Vec<(f32, f32)> = (0..n_cap)
        .map(|j| {
            let a = phi0 + j as f64 * golden;
            (a.sin() as f32, a.cos() as f32)
        })
        .collect();
    let mut first = vec![n_cap as u32; h * w];
    let (cy, cx) = ((h / 2) as f32, (w / 2) as f32);
    try_for_each_run(&mut first, w, threads, |row0, rows| {
        for (k, f) in rows.iter_mut().enumerate() {
            let (y, x) = ((row0 + k / w) as f32 - cy, (k % w) as f32 - cx);
            if let Some(j) = trig.iter().position(|&(s, c)| (x * s - y * c).abs() < 0.5) {
                *f = j as u32;
            }
        }
        Ok::<(), Error>(())
    })?;
    let mut counts = vec![0u64; n_cap + 1];
    for &f in &first {
        counts[f as usize] += 1;
    }
    let cells = (h * w) as f32;
    let mut run = 0u64;
    let coverage = counts
        .iter()
        .map(|&n| {
            run += n;
            run as f32 / cells
        })
        .collect();
    Ok((first, coverage))
}

/// The mask the owner's rule keeps for `target`.
fn oracle(h: usize, w: usize, phi0: f64, target: f32) -> Vec<f32> {
    let (first, coverage) = owner_cover(h, w, phi0, 3).unwrap();
    let idx = coverage
        .iter()
        .position(|&c| c >= target)
        .unwrap_or(coverage.len());
    let n = (idx + 1).max(1) as u32;
    first
        .iter()
        .map(|&f| if f < n { 1.0 } else { 0.0 })
        .collect()
}

#[test]
fn the_rasterised_mask_is_the_per_cell_rule_on_random_planes() {
    let mut s = 0x9e37_79b9_7f4a_7c15u64;
    let mut next = move || {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        (s >> 11) as f64 / (1u64 << 53) as f64
    };
    for case in 0..200 {
        let h = 1 + (next() * 70.0) as usize;
        let w = 1 + (next() * 70.0) as usize;
        let phi0 = next() * std::f64::consts::TAU;
        let target = match case % 5 {
            0 => 1.0,
            1 => 0.0,
            _ => next() as f32,
        };
        let got = spoke_cover(h, w, phi0, target);
        let want = oracle(h, w, phi0, target);
        assert_eq!(got, want, "h={h} w={w} phi0={phi0} target={target}");
    }
}

#[test]
fn a_non_finite_phase_keeps_every_cell_as_the_owner() {
    assert_eq!(
        spoke_cover(6, 5, f64::NAN, 0.3),
        oracle(6, 5, f64::NAN, 0.3)
    );
}
