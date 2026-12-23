//! `pruno` on coil data with an exact null space; the NumPy reference and real slices are in
//! `tests/test_solvers_pruno.py`.

use crate::core::meta::Meta;
use crate::solvers::check::{Shape, hard, solver};
use crate::solvers::meta::Input;
use crate::solvers::run_cpu::{Slices, solve};
use crate::solvers::space::{C32, Coils, Given, Grid, Lead};
use crate::solvers::tests::{draw, off};

const N: usize = 24;
const C: usize = 4;

/// Coil k-space `y_c = h_c * image`, circular, `h_c` of 3 x 3 taps: `h_b * y_a - h_a * y_b = 0`
/// for every pair, a null space the calibration holds exactly.
fn planted(seed: u64) -> Vec<C32> {
    let image = draw(seed, N * N);
    let taps = draw(seed + 100, C * 9);
    (0..C * N * N)
        .map(|e| {
            let (c, i, j) = (e / (N * N), e / N % N, e % N);
            (0..9)
                .map(|t| {
                    taps[c * 9 + t] * image[(i + N + t / 3 - 1) % N * N + (j + N + t % 3 - 1) % N]
                })
                .sum()
        })
        .collect()
}

/// Every second column, and `acs` columns about the centre.
fn lines(acs: usize) -> Vec<f32> {
    let from = N / 2 - acs / 2;
    (0..N * N)
        .map(|e| {
            f32::from(u8::from(
                (e % N).is_multiple_of(2) || (from..from + acs).contains(&(e % N)),
            ))
        })
        .collect()
}

fn fill(
    y: &[C32],
    mask: &[f32],
    given: &[(&str, Meta)],
    threads: usize,
) -> crate::core::error::Result<Vec<C32>> {
    let items = y.len() / (C * N * N);
    let one = Lead {
        items: 1,
        frames: 1,
    };
    let shape = Shape {
        coils: Coils {
            grid: Grid {
                items,
                frames: 1,
                h: N,
                w: N,
            },
            sets: 1,
            coils: C,
            maps: one,
        },
        mask: one,
        maps: false,
        inputs: vec![Input::Mask],
        axes: vec![],
        arrays: vec![],
    };
    let given: Vec<(String, Meta)> = (given.iter())
        .map(|(k, v)| (k.to_string(), v.clone()))
        .collect();
    let p = hard(solver("pruno")?, &shape, &given)?;
    let a = Slices {
        y: Given::Kspace(y),
        maps: None,
        mask,
        x_init: None,
        x_ref: None,
        arrays: vec![],
    };
    let mut x = vec![C32::new(f32::NAN, 1.0); y.len()];
    solve("pruno", &shape, &p, &a, vec![&mut x], threads)?;
    Ok(x)
}

fn sampled(y: &[C32], mask: &[f32]) -> Vec<C32> {
    (y.iter().enumerate())
        .map(|(e, v)| v * mask[e % (N * N)])
        .collect()
}

const EXACT: [(&str, Meta); 3] = [
    ("threshold", Meta::Float(3e-3)),
    ("max_iter", Meta::Int(300)),
    ("tol", Meta::Float(1e-6)),
];

#[test]
fn data_with_an_exact_null_space_is_recovered() {
    let full = planted(3);
    let mask = lines(12);
    let y = sampled(&full, &mask);
    let x = fill(&y, &mask, &EXACT, 3).unwrap();
    let (err, zero) = (off(&x, &full), off(&y, &full));
    assert!(err < 1e-3 && zero > 0.3, "{err} {zero}");
    // Sampled values are held.
    for (e, (a, b)) in x.iter().zip(&y).enumerate() {
        assert!(mask[e % (N * N)] == 0.0 || a == b);
    }
}

#[test]
fn an_item_has_the_same_bits_alone_and_in_a_batch() {
    let mask = lines(12);
    let (a, b) = (sampled(&planted(3), &mask), sampled(&planted(9), &mask));
    let both = fill(&[a.clone(), b.clone()].concat(), &mask, &[], 4).unwrap();
    for (i, y) in [a, b].iter().enumerate() {
        let alone = fill(y, &mask, &[], 1).unwrap();
        assert_eq!(alone, both[i * y.len()..(i + 1) * y.len()]);
    }
}

#[test]
fn a_calibration_block_with_too_few_windows_is_refused() {
    let mask = lines(6);
    let y = sampled(&planted(3), &mask);
    let t = fill(&y, &mask, &[("window_h", Meta::Int(11))], 1)
        .unwrap_err()
        .to_string();
    assert!(t.contains("unknowns need as many"), "{t}");
    let t = hard(
        solver("pruno").unwrap(),
        &Shape {
            coils: Coils {
                grid: Grid {
                    items: 1,
                    frames: 1,
                    h: N,
                    w: N,
                },
                sets: 1,
                coils: C,
                maps: Lead {
                    items: 1,
                    frames: 1,
                },
            },
            mask: Lead {
                items: 1,
                frames: 1,
            },
            maps: false,
            inputs: vec![],
            axes: vec![],
            arrays: vec![],
        },
        &[],
    )
    .unwrap_err()
    .to_string();
    assert!(t.contains("mask"), "{t}");
}
