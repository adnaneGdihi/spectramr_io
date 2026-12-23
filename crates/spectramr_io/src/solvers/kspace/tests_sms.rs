//! slice-GRAPPA on planted data with known answers; the NumPy reference on real slices is in
//! `tests/test_solvers_slice_grappa.py`.

use crate::core::meta::Meta;
use crate::solvers::check::{Shape, hard, solver};
use crate::solvers::run_cpu::{Data, Slices, solve};
use crate::solvers::space::{C32, Coils, Given, Grid, Lead};
use crate::solvers::tests::{draw, off};

const N: usize = 24;
const C: usize = 4;
const S: usize = 2;

/// White noise: slice 0 in coils 0 and 1 only, slice 1 in the others.
fn slices(seed: u64) -> Vec<C32> {
    let mut k = draw(seed, S * C * N * N);
    for (e, v) in k.iter_mut().enumerate() {
        let (s, c) = (e / (C * N * N), e / (N * N) % C);
        if c / 2 != s {
            *v = C32::default();
        }
    }
    k
}

/// The sum of the slices, slice 1 shifted by half the field of view: `(-1)^m` along `w`.
fn collapsed(k: &[C32]) -> Vec<C32> {
    (0..C * N * N)
        .map(|e| {
            let sign = if (e % N) % 2 == N / 2 % 2 { 1.0 } else { -1.0 };
            k[e] + k[C * N * N + e] * sign
        })
        .collect()
}

fn separate(
    y: &[C32],
    calib: &[C32],
    given: &[(&str, Meta)],
    threads: usize,
) -> crate::core::error::Result<Vec<C32>> {
    let items = y.len() / (C * N * N);
    let grid = Grid {
        items,
        frames: 1,
        h: N,
        w: N,
    };
    let one = Lead {
        items: 1,
        frames: 1,
    };
    let lead = calib.len() / (S * C * N * N);
    let shape = Shape {
        coils: Coils {
            grid,
            sets: 1,
            coils: C,
            maps: one,
        },
        mask: one,
        maps: false,
        inputs: vec![],
        axes: vec![],
        arrays: vec![
            ("calibration".into(), vec![lead, S, C, N, N]),
            ("shifts".into(), vec![S]),
        ],
    };
    let given: Vec<(String, Meta)> = (given.iter())
        .map(|(k, v)| (k.to_string(), v.clone()))
        .collect();
    let shifts = [0.0, 0.5];
    let host = vec![("shifts".to_string(), shifts.to_vec())];
    let p = hard(solver("slice_grappa")?, &shape, &given)?.with_host(host);
    let mask = vec![1.0; N * N];
    let a = Slices {
        y: Given::Kspace(y),
        maps: None,
        mask: &mask,
        x_init: None,
        x_ref: None,
        arrays: vec![Data::Complex(calib), Data::Real(&shifts)],
    };
    let mut x = vec![C32::new(f32::NAN, 1.0); S * y.len()];
    solve("slice_grappa", &shape, &p, &a, vec![&mut x], threads)?;
    Ok(x)
}

#[test]
fn slices_in_coils_of_their_own_are_separated_exactly() {
    let k = slices(3);
    for split in [false, true] {
        let given = [("split", Meta::Bool(split)), ("lam", Meta::Float(1e-9))];
        let x = separate(&collapsed(&k), &k, &given, 3).unwrap();
        let err = off(&x, &k);
        assert!(err < 1e-5, "split {split}: {err}");
    }
}

#[test]
fn an_item_has_the_same_bits_alone_and_in_a_batch() {
    let (a, b) = (slices(3), slices(9));
    let y = [collapsed(&a), collapsed(&b)].concat();
    let calib = [a.clone(), b.clone()].concat();
    let both = separate(&y, &calib, &[], 4).unwrap();
    for (i, k) in [a, b].iter().enumerate() {
        let alone = separate(&collapsed(k), k, &[], 1).unwrap();
        assert_eq!(alone, both[i * k.len()..(i + 1) * k.len()]);
    }
    // One calibration for both.
    let shared = separate(&y, &calib[..S * C * N * N], &[], 2).unwrap();
    assert_eq!(shared[..S * C * N * N], both[..S * C * N * N]);
}

#[test]
fn what_cannot_be_fitted_is_named() {
    let k = slices(3);
    let y = collapsed(&k);
    let refused = |given: &[(&str, Meta)]| separate(&y, &k, given, 1).unwrap_err().to_string();
    assert!(refused(&[("window_h", Meta::Int(4))]).contains("must be odd"));
    assert!(refused(&[("window_w", Meta::Int(25))]).contains("smaller than the window"));
    let few = [("lam", Meta::Float(0.0)), ("window_h", Meta::Int(23))];
    assert!(refused(&few).contains("need lam > 0"));
}
