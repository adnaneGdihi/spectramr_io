//! The k-t mask keeps the centred `max(1, round(n f))` box on each axis and its sample budget.
//! The named ACS rule itself is pinned in `masks::tests`, and the mask values by `tests_flow`'s
//! owner goldens.

use super::super::kernels::math::axis::{centred, linspace_f32};
use super::super::kernels::select::topk_into;
use super::super::rng::Stream;
use super::super::rng::normal::ln;
use super::kt::KtMask;

#[test]
fn the_mask_keeps_its_centre_box_and_budget() {
    let kt = KtMask {
        grid: [12, 9],
        acceleration: 4.0,
        center_fraction: 0.25,
        sigma: 0.4,
    };
    let (budget, centre) = kt.plan().unwrap();
    assert_eq!(budget, 27);
    // round(12 * 0.25) = 3 rows, round(9 * 0.25) = 2 columns.
    let (rows, cols) = (centred(12, 3), centred(9, 2));
    let want: Vec<bool> = (0..108)
        .map(|i| rows.contains(&(i / 9)) && cols.contains(&(i % 9)))
        .collect();
    assert_eq!(centre, want);
}

/// The definition: each frame's keys one by one, then the sorted top-k of `topk_into`.
fn by_topk(kt: &KtMask, line: bool, uniform: &[f32]) -> Vec<f32> {
    let (budget, centre) = kt.plan().unwrap();
    let [h, w] = kt.grid;
    let n = h * w;
    let (gy, gz) = (linspace_f32(-1.0, 1.0, h), linspace_f32(-1.0, 1.0, w));
    let two_s2 = (2.0 * kt.sigma.powf(2.0)) as f32;
    let (lo, hi) = (1e-12f64 as f32, (1.0 - 1e-7f64) as f32);
    let mut out = vec![0.0f32; uniform.len()];
    let (mut vals, mut idx, mut scratch) = (vec![0.0; budget], vec![0; budget], vec![0; n]);
    for (u, o) in uniform.chunks_exact(n).zip(out.chunks_exact_mut(n)) {
        let keys: Vec<f32> = (0..n)
            .map(|i| {
                let (a, b) = (gy[i / w], if line { 0.0 } else { gz[i % w] });
                if centre[i] {
                    f32::INFINITY
                } else {
                    -(a * a + b * b) / two_s2 - ln(-ln(u[i].clamp(lo, hi)))
                }
            })
            .collect();
        topk_into(&keys, budget, true, &mut vals, &mut idx, &mut scratch).unwrap();
        idx.iter().for_each(|&i| o[i as usize] = 1.0);
    }
    out
}

fn filled(kt: &KtMask, line: bool, threads: usize, uniform: &[f32]) -> Vec<f32> {
    let n = kt.grid[0] * kt.grid[1];
    let mut out = vec![7.0f32; uniform.len()];
    kt.fill(line, threads, &mut out, |f, u| {
        u.copy_from_slice(&uniform[f * n..][..n]);
        Ok(())
    })
    .unwrap();
    out
}

#[test]
fn the_masks_are_the_sorted_top_ks_at_any_thread_count() {
    // The last grid passes the parallel threshold; sigma 1e-30 makes every density -inf or NaN.
    for (grid, frames) in [
        ([1usize, 1usize], 3usize),
        ([7, 1], 5),
        ([33, 17], 4),
        ([48, 40], 9),
        ([131, 1], 11),
        ([129, 127], 7),
    ] {
        let n = grid[0] * grid[1];
        for r in [1.0, 2.0, 2.7, 8.0, n as f64, 3.0 * n as f64] {
            for (center_fraction, sigma) in [(0.0, 0.3), (0.05, 0.3), (0.0, 1e-30)] {
                let kt = KtMask {
                    grid,
                    acceleration: r,
                    center_fraction,
                    sigma,
                };
                if kt.plan().is_err() {
                    continue;
                }
                let mut u = vec![0f32; frames * n];
                Stream::from_seed(11).fill_uniform_f32(3, &mut u).unwrap();
                // Coarse uniforms tie many keys at the budget's edge.
                let coarse: Vec<f32> = u.iter().map(|v| (v * 4.0).floor() / 4.0).collect();
                for u in [&u, &coarse] {
                    for line in [false, grid[1] == 1] {
                        let want = by_topk(&kt, line, u);
                        for t in [1, 2, 3, 8] {
                            assert!(
                                filled(&kt, line, t, u) == want,
                                "{grid:?} R {r} cf {center_fraction} sigma {sigma} t {t}"
                            );
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn a_wrong_uniform_length_raises() {
    let kt = KtMask {
        grid: [8, 8],
        acceleration: 2.0,
        center_fraction: 0.1,
        sigma: 0.3,
    };
    assert!(kt.mask(2, &[0.5; 127]).is_err());
}
