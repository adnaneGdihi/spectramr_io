//! `grasp` against the exact non-uniform DFT and closed forms.

use crate::core::meta::Meta;
use crate::solvers::check::{Shape, hard, solver};
use crate::solvers::methods::{STATS, Stat};
use crate::solvers::noncart::tests::{dense, points};
use crate::solvers::run_cpu::{Data, Slices, solve};
use crate::solvers::space::{C32, Coils, Grid};
use crate::solvers::tests::{C64, ONE, draw, least_squares, off, wide};
use crate::solvers::types::Given;

const PLANE: (usize, usize) = (8, 10);
const N: usize = 80;
const E: usize = 3;
const M: usize = 70;
const COILS: usize = 3;

struct Series {
    items: usize,
    y: Vec<C32>,
    maps: Vec<C32>,
    traj: Vec<f32>,
}

impl Series {
    fn new(items: usize) -> Self {
        Series {
            items,
            y: draw(41, items * E * COILS * M),
            maps: draw(42, COILS * N).iter().map(|z| z * 0.4).collect(),
            traj: points(43, items * E, M),
        }
    }

    fn shape(&self) -> Shape {
        Shape {
            coils: Coils {
                grid: Grid {
                    items: self.items,
                    frames: E,
                    h: PLANE.0,
                    w: PLANE.1,
                },
                sets: 1,
                coils: COILS,
                maps: ONE,
            },
            axes: vec![E],
            mask: ONE,
            maps: true,
            inputs: vec![],
            arrays: vec![("trajectory".into(), vec![self.items, E, 2, M])],
        }
    }

    fn solve(&self, given: &[(&str, Meta)]) -> (Vec<C32>, Vec<f64>) {
        let shape = self.shape();
        let given: Vec<_> = (given.iter())
            .map(|(k, v)| (k.to_string(), v.clone()))
            .collect();
        let p = hard(solver("grasp").unwrap(), &shape, &given).unwrap();
        let mut x = vec![C32::default(); self.items * E * N];
        let ones = vec![1.0; M];
        let slices = Slices {
            y: Given::Kspace(&self.y),
            maps: Some(&self.maps),
            mask: &ones,
            x_init: None,
            x_ref: None,
            arrays: vec![Data::Real(&self.traj)],
        };
        let r = solve("grasp", &shape, &p, &slices, vec![&mut x], 2).unwrap();
        (x, r)
    }

    /// The dense operator and the data of frame `f` of item `i`.
    fn frame(&self, i: usize, f: usize) -> (Vec<Vec<C64>>, &[C32]) {
        let (at, d) = (i * E + f, COILS * M);
        let a = dense(PLANE, &self.traj[2 * M * at..2 * M * (at + 1)], &self.maps);
        (a, &self.y[d * at..d * (at + 1)])
    }
}

fn params(lam: f64, max_iter: i64) -> Vec<(&'static str, Meta)> {
    vec![
        ("lam", Meta::Float(lam)),
        ("max_iter", Meta::Int(max_iter)),
        ("tol", Meta::Float(0.0)),
    ]
}

/// At the minimiser the dual of the differences is the running sum of the gradients of the frames:
/// it ends at 0, stays within `lam`, and is `lam d / |d|` wherever the difference `d` is not 0.
#[test]
fn the_gradients_of_the_frames_certify_the_minimum() {
    let s = Series::new(2);
    let (x, r) = s.solve(&params(0.05, 6000));
    let stat = |k: Stat, i: usize| r[k as usize * r.len() / STATS.len() + i];
    for i in 0..2 {
        let lam = stat(Stat::Lam, i);
        let x: Vec<C64> = x[i * E * N..][..E * N].iter().map(wide).collect();
        let mut dual = vec![C64::default(); N];
        let (mut fit, mut tv, mut pairing, mut worst) = (0.0, 0.0, 0.0, 0.0f64);
        for f in 0..E {
            let (a, y) = s.frame(i, f);
            for (row, y) in a.iter().zip(y) {
                let ax: C64 = row.iter().zip(&x[f * N..]).map(|(a, x)| a * x).sum();
                let e = ax - wide(y);
                fit += 0.5 * e.norm_sqr();
                (dual.iter_mut().zip(row)).for_each(|(v, a)| *v += a.conj() * e);
            }
            if f + 1 < E {
                for (e, v) in dual.iter().enumerate() {
                    let d = x[(f + 1) * N + e] - x[f * N + e];
                    tv += lam * d.norm();
                    pairing += (v.conj() * d).re;
                    worst = worst.max(v.norm() / lam);
                }
            }
        }
        let end = dual.iter().map(|v| v.norm()).fold(0.0, f64::max) / lam;
        let j = stat(Stat::Objective, i);
        eprintln!(
            "item {i}: dual {worst:.6} of lam, {end:.1e} at the end, gap {:.1e}",
            (tv - pairing) / j
        );
        assert!(worst < 1.005, "the dual leaves its ball: {worst}");
        assert!(end < 5e-3, "the gradients of the frames sum to {end} lam");
        assert!((tv - pairing).abs() < 1e-3 * j, "a gap of {}", tv - pairing);
        assert!((j - fit - tv).abs() < 1e-4 * j, "{j} against {}", fit + tv);
    }
}

/// Without a weight every frame is its own least-squares image; with a large one they are all the
/// image that fits every frame's samples.
#[test]
fn the_weight_goes_from_separate_frames_to_one_image() {
    let s = Series::new(1);
    let (free, _) = s.solve(&params(0.0, 4000));
    let (mut all, mut y) = (Vec::new(), Vec::new());
    for f in 0..E {
        let (a, d) = s.frame(0, f);
        let want = least_squares(&a, d, 0.0);
        let e = off(&free[f * N..][..N], &want);
        assert!(e < 1e-3, "frame {f} is {e} off its own fit");
        all.extend(a);
        y.extend_from_slice(d);
    }
    let want = least_squares(&all, &y, 0.0);
    let (still, _) = s.solve(&params(10.0, 4000));
    for x in still.chunks(N) {
        let e = off(x, &want);
        assert!(e < 1e-3, "{e} off the fit of all frames");
    }
}

/// An item is the same alone and in a batch, with its own trajectories.
#[test]
fn an_item_is_solved_alone() {
    let both = Series::new(2);
    let (x, _) = both.solve(&params(0.02, 40));
    for i in 0..2 {
        let own = Series {
            items: 1,
            y: both.y[i * E * COILS * M..][..E * COILS * M].to_vec(),
            maps: both.maps.clone(),
            traj: both.traj[i * E * 2 * M..][..E * 2 * M].to_vec(),
        };
        assert_eq!(own.solve(&params(0.02, 40)).0, x[i * E * N..][..E * N]);
    }
}

#[test]
fn a_trajectory_for_other_frames_is_refused() {
    let given = [("lam".to_string(), Meta::Float(0.1))];
    let m = solver("grasp").unwrap();
    for dims in [vec![1, E + 1, 2, M], vec![1, 1, 2, M], vec![1, E, 3, M]] {
        let mut shape = Series::new(1).shape();
        shape.arrays[0].1 = dims;
        assert!(hard(m, &shape, &given).is_err());
    }
    let mut shape = Series::new(1).shape();
    (shape.coils.grid.frames, shape.axes) = (1, vec![1]);
    shape.arrays[0].1 = vec![1, 1, 2, M];
    let e = hard(m, &shape, &given).unwrap_err();
    assert!(e.to_string().contains("couples the frames"), "{e}");
}
