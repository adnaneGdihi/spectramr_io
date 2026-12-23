//! The k-space methods on synthetic coil data with known answers; the references on real data are
//! in `tests/test_solvers_kspace.py`.

use super::calib::{Calib, Ops, Systems, upload};
use super::geometry::calibration_block;
use crate::core::meta::Meta;
use crate::solvers::check::{Shape, hard, solver};
use crate::solvers::meta::Input;
use crate::solvers::run_cpu::{Slices, solve};
use crate::solvers::space::{C32, Coils, Given, Grid, Lead, Space};
use crate::solvers::space_cpu::{CpuSpace, CpuVector};
use crate::solvers::tests::{C64, draw, least_squares, off, wide};

pub const H: usize = 24;
pub const W: usize = 32;
const C: usize = 4;

/// Every `r`-th column and `acs` columns about the centre.
pub fn lines(r: usize, acs: usize) -> Vec<f32> {
    let from = W / 2 - acs / 2;
    (0..H * W)
        .map(|e| {
            f32::from(u8::from(
                (e % W).is_multiple_of(r) || (from..from + acs).contains(&(e % W)),
            ))
        })
        .collect()
}

/// Coil k-space `s_c (*) X`, `s_c` random 3 x 3 kernels, convolved circularly: every sample is an
/// exact combination of its `R = 2` neighbours in a 5 x 5 window, away from the border.
pub fn predictable(seed: u64) -> Vec<C32> {
    let (x, s) = (draw(seed, H * W), draw(seed + 1, C * 9));
    (0..C * H * W)
        .map(|e| {
            let (c, i, j) = (e / (H * W), e % (H * W) / W, e % W);
            (0..9)
                .map(|t| s[c * 9 + t] * x[(i + H + 1 - t / 3) % H * W + (j + W + 1 - t % 3) % W])
                .sum()
        })
        .collect()
}

pub fn shape(items: usize, mask_items: usize) -> Shape {
    let grid = Grid {
        items,
        frames: 1,
        h: H,
        w: W,
    };
    let coils = Coils {
        grid,
        sets: 1,
        coils: C,
        maps: Lead {
            items: 1,
            frames: 1,
        },
    };
    Shape {
        coils,
        mask: Lead {
            items: mask_items,
            frames: 1,
        },
        maps: false,
        inputs: vec![Input::Mask],
        axes: vec![],
        arrays: vec![],
        values: vec![],
    }
}

pub fn run(
    name: &str,
    (y, mask): (&[C32], &[f32]),
    given: &[(&str, Meta)],
    threads: usize,
) -> crate::core::error::Result<(Vec<C32>, Vec<f64>)> {
    let items = y.len() / (C * H * W);
    let shape = shape(items, mask.len() / (H * W));
    let given: Vec<(String, Meta)> = (given.iter())
        .map(|(k, v)| (k.to_string(), v.clone()))
        .collect();
    let p = hard(solver(name)?, &shape, &given)?;
    let mut x = vec![C32::new(f32::NAN, 1.0); y.len()];
    let a = Slices {
        y: Given::Kspace(y),
        maps: None,
        mask,
        x_init: None,
        x_ref: None,
        arrays: vec![],
    };
    let stats = solve(name, &shape, &p, &a, vec![&mut x], threads)?;
    Ok((x, stats))
}

/// The unsampled points at least two samples from the border, over all coils.
pub fn inside(mask: &[f32], x: &[C32]) -> Vec<C32> {
    (0..x.len())
        .filter(|&e| {
            let (i, j) = (e % (H * W) / W, e % W);
            mask[i * W + j] == 0.0 && (2..H - 2).contains(&i) && (2..W - 2).contains(&j)
        })
        .map(|e| x[e])
        .collect()
}

/// The weights against a Gaussian elimination of `(A^H A + lam0 I) w = A^H t`, `A` built window by
/// window in double precision.
#[test]
fn the_weights_solve_the_ridge_problem_of_their_own_matrix() {
    let (y, mask) = (draw(3, C * H * W), lines(2, 12));
    let c = Calib {
        coils: C,
        plane: (H, W),
        window: (3, 5),
        block: calibration_block(&mask, (H, W), (5, 5)),
    };
    // Columns 1 and 3 of every row of the window.
    let taps: Vec<usize> = (0..15).filter(|t| t % 5 == 1 || t % 5 == 3).collect();
    let mut sys = Systems::new(C);
    let sources = taps
        .iter()
        .flat_map(|&t| (0..C).map(move |k| c.column(t, k)));
    sys.push(sources, (0..C).map(|k| c.column(c.centre(), k)));
    let s = CpuSpace::new(1, 2);
    let y = CpuVector::In(&y);
    let mut gram = s.wide(c.unknowns().pow(2)).unwrap();
    let mut windows = s.gram_scratch(std::slice::from_ref(&c)).unwrap();
    s.calib_gram(&c, 0..1, &y, &mut windows, &mut gram).unwrap();
    let mut weights = s.vector(sys.weights()).unwrap();
    let ids = upload(&s, &sys).unwrap();
    let mut scratch = s.solve_scratch(std::slice::from_ref(&sys)).unwrap();
    s.ridge_solve(
        (&sys, &ids),
        (c.unknowns(), 0.01),
        0..1,
        &gram,
        &mut scratch,
        &mut weights,
    )
    .unwrap();

    let sample =
        |coil: usize, t: usize, r: usize| y.get()[coil * H * W + c.origin(r) + c.offset(t)];
    let a: Vec<Vec<C64>> = (0..c.equations())
        .map(|r| {
            (taps.iter())
                .flat_map(|&t| (0..C).map(move |k| (t, k)))
                .map(|(t, k)| wide(&sample(k, t, r)))
                .collect()
        })
        .collect();
    let n = a[0].len();
    let gram_norm: f64 = (0..n * n)
        .map(|e| {
            a.iter()
                .map(|r| r[e / n].conj() * r[e % n])
                .sum::<C64>()
                .norm_sqr()
        })
        .sum::<f64>()
        .sqrt();
    let load = 0.01 * gram_norm / n as f64;
    for target in 0..C {
        let t: Vec<C32> = (0..c.equations())
            .map(|r| sample(target, c.centre(), r))
            .collect();
        let want = least_squares(&a, &t, load);
        let got: Vec<C32> = (0..n).map(|k| weights.get()[target * n + k]).collect();
        let err = off(&got, &want);
        assert!(err < 1e-5, "coil {target}: {err}");
    }
}

#[test]
fn grappa_recovers_predictable_kspace_and_keeps_the_samples() {
    let (full, mask) = (predictable(11), lines(2, 12));
    let y: Vec<C32> = (full.iter().enumerate())
        .map(|(e, &v)| v * mask[e % (H * W)])
        .collect();
    let (x, stats) = run("grappa", (&y, &mask), &[("lam", Meta::Float(1e-10))], 3).unwrap();
    assert_eq!(stats[0], 1.0, "status");
    for (e, (a, b)) in x.iter().zip(&y).enumerate() {
        if mask[e % (H * W)] == 1.0 {
            assert_eq!(
                (a.re.to_bits(), a.im.to_bits()),
                (b.re.to_bits(), b.im.to_bits())
            );
        }
    }
    let err = off(&inside(&mask, &x), &inside(&mask, &full));
    assert!(err < 1e-4, "{err}");
    // What lies under the mask's zeros is not read.
    let dirty: Vec<C32> = (y.iter().enumerate())
        .map(|(e, &v)| {
            if mask[e % (H * W)] == 1.0 {
                v
            } else {
                C32::new(7.0, -3.0)
            }
        })
        .collect();
    let again = run("grappa", (&dirty, &mask), &[("lam", Meta::Float(1e-10))], 1).unwrap();
    assert_eq!(again.0, x);
}

/// Three items, each with its own mask, solved together and alone.
#[test]
fn an_item_has_the_same_bits_alone_and_in_a_batch() {
    let n = C * H * W;
    let y: Vec<C32> = [draw(1, n), draw(2, n), predictable(5)].concat();
    let each = [lines(2, 12), lines(3, 10), lines(2, 8)];
    let (all, _) = run("grappa", (&y, &each.concat()), &[], 4).unwrap();
    for i in 0..3 {
        let alone = run("grappa", (&y[i * n..(i + 1) * n], &each[i]), &[], 1).unwrap();
        assert_eq!(alone.0, all[i * n..(i + 1) * n], "item {i}");
    }
    // One mask for all.
    let (shared, _) = run("grappa", (&y, &each[0]), &[], 2).unwrap();
    assert_eq!(shared[..n], all[..n]);
}

#[test]
fn grappa_names_what_it_cannot_do() {
    let y = draw(1, C * H * W);
    let refused = |mask: &[f32], opts: &[(&str, Meta)]| {
        run("grappa", (&y, mask), opts, 1).unwrap_err().to_string()
    };
    let t = refused(&lines(2, 2), &[("window_w", Meta::Int(7))]);
    assert!(t.contains("24 x 3") && t.contains("5 x 7"), "{t}");
    let t = refused(&lines(2, 12), &[("window_h", Meta::Int(4))]);
    assert!(t.contains("window_h must be odd"), "{t}");
    let few = [("lam", Meta::Float(0.0)), ("window_h", Meta::Int(23))];
    let t = refused(&lines(2, 6), &few);
    assert!(t.contains("need lam > 0"), "{t}");
    let mut s = shape(1, 1);
    s.maps = true;
    let t = hard(solver("grappa").unwrap(), &s, &[])
        .unwrap_err()
        .to_string();
    assert!(t.contains("does not read maps"), "{t}");
}
