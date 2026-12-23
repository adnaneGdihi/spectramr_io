//! The non-Cartesian operator and methods against the exact non-uniform DFT and closed forms.

use super::super::check::{Shape, hard, solver};
use super::super::meta::Input;
use super::super::ops::Operator;
use super::super::run_cpu::{Data, Slices, solve};
use super::super::space::{C32, Coils, Grid, Space};
use super::super::space_cpu::{CpuSpace, CpuVector, CpuWeights};
use super::super::tests::{C64, ONE, draw, inner, least_squares, off, wide};
use super::super::types::Given;
use super::sense_nufft::{Off, SenseNufft};
use crate::core::error::Result;
use crate::core::meta::Meta;

const H: usize = 8;
const W: usize = 10;

/// `(T, 2, M)` random points of `[-pi, pi]^2`.
pub fn points(seed: u64, t: usize, m: usize) -> Vec<f32> {
    draw(seed, t * m)
        .iter()
        .flat_map(|z| [z.re, z.im])
        .map(|v| (v * 1.3).sin() * 3.14)
        .collect::<Vec<f32>>()
        .chunks(2 * m)
        .flat_map(|c| (c.iter().step_by(2).copied()).chain(c.iter().skip(1).step_by(2).copied()))
        .collect()
}

/// The full Cartesian grid of an `H x W` image as a trajectory.
fn grid_points() -> Vec<f32> {
    let k = |i: usize, n: usize| (i as f32 - (n / 2) as f32) * std::f32::consts::TAU / n as f32;
    let rows = (0..H * W).map(|j| k(j / W, H));
    rows.chain((0..H * W).map(|j| k(j % W, W))).collect()
}

fn coils(items: usize, n: usize) -> Coils {
    Coils {
        grid: Grid {
            items,
            frames: 1,
            h: H,
            w: W,
        },
        sets: 1,
        coils: n,
        maps: ONE,
    }
}

/// The dense `N S` of one `h x w` item: `exp(-i k_j . (n - N/2)) s_c(n)`.
pub fn dense((h, w): (usize, usize), traj: &[f32], maps: &[C32]) -> Vec<Vec<C64>> {
    let m = traj.len() / 2;
    let mut rows = Vec::new();
    for s in maps.chunks(h * w) {
        for j in 0..m {
            let row = (0..h * w).map(|e| {
                let at = |i: usize, n: usize| i as f64 - (n / 2) as f64;
                let phase =
                    f64::from(traj[j]) * at(e / w, h) + f64::from(traj[m + j]) * at(e % w, w);
                C64::from_polar(1.0, -phase) * wide(&s[e])
            });
            rows.push(row.collect());
        }
    }
    rows
}

struct Call {
    c: Coils,
    y: Vec<C32>,
    maps: Vec<C32>,
    traj: Vec<f32>,
    traj_items: usize,
    root: Vec<f32>,
    weighted: bool,
}

impl Call {
    fn new(items: usize, n: usize, traj: Vec<f32>, traj_items: usize) -> Self {
        let m = traj.len() / 2 / traj_items;
        Call {
            c: coils(items, n),
            y: draw(11, items * n * m),
            maps: draw(12, n * H * W).iter().map(|z| z * 0.4).collect(),
            traj,
            traj_items,
            root: vec![1.0; m],
            weighted: false,
        }
    }

    fn m(&self) -> usize {
        self.root.len()
    }

    fn item(&self, i: usize) -> Call {
        let (n, m) = (self.c.data_len_of(self.m()), 2 * self.m());
        let t = i % self.traj_items;
        Call {
            c: coils(1, self.c.coils),
            y: self.y[i * n..(i + 1) * n].to_vec(),
            maps: self.maps.clone(),
            traj: self.traj[t * m..(t + 1) * m].to_vec(),
            traj_items: 1,
            root: self.root.clone(),
            weighted: self.weighted,
        }
    }

    fn solve(&self, name: &str, given: &[(&str, Meta)]) -> Result<(Vec<C32>, Vec<f64>)> {
        let shape = Shape {
            coils: self.c,
            axes: vec![],
            mask: ONE,
            maps: true,
            inputs: if self.weighted {
                vec![Input::Weights]
            } else {
                vec![]
            },
            arrays: vec![("trajectory".into(), vec![self.traj_items, 2, self.m()])],
        };
        let given: Vec<(String, Meta)> = (given.iter())
            .map(|(k, v)| (k.to_string(), v.clone()))
            .collect();
        let p = hard(solver(name)?, &shape, &given)?;
        let mut x = vec![C32::new(f32::NAN, 0.0); self.c.grid.items * H * W];
        let slices = Slices {
            y: Given::Kspace(&self.y),
            maps: Some(&self.maps),
            mask: &self.root,
            x_init: None,
            x_ref: None,
            arrays: vec![Data::Real(&self.traj)],
        };
        let r = solve(name, &shape, &p, &slices, vec![&mut x], 2)?;
        Ok((x, r))
    }
}

impl Coils {
    fn data_len_of(&self, m: usize) -> usize {
        self.coils * self.grid.frames * m
    }
}

fn exact(number: f64) -> [(&'static str, Meta); 4] {
    [
        ("mu", Meta::Float(number)),
        ("lambda_scale", Meta::Str("absolute".into())),
        ("max_iter", Meta::Int(300)),
        ("tol", Meta::Float(0.0)),
    ]
}

#[test]
fn the_operator_is_adjoint_and_its_toeplitz_normal_is_forward_then_adjoint() {
    let (c, m) = (coils(1, 3), 150);
    let s = CpuSpace::new(1, 2);
    let traj = points(3, 1, m);
    let root: Vec<f32> = draw(4, m).iter().map(|z| z.re.abs()).collect();
    let maps = draw(5, 3 * H * W);
    let off_grid = Off::<CpuSpace> {
        traj: &CpuWeights::In(&traj),
        items: 1,
        m,
    };
    let root = (CpuWeights::In(&root[..]), ONE);
    let maps = Some(CpuVector::In(&maps));
    let mut a = SenseNufft::new(&s, c, maps, &off_grid, root, true).unwrap();
    let (x, y) = (draw(6, H * W), draw(7, 3 * m));
    let mut ax = CpuVector::Own(vec![C32::default(); 3 * m]);
    let mut aty = CpuVector::Own(vec![C32::default(); H * W]);
    a.forward(&s, &CpuVector::In(&x), &mut ax).unwrap();
    a.adjoint(&s, &CpuVector::In(&y), &mut aty).unwrap();
    let (l, r) = (inner(ax.get(), &y), inner(&x, aty.get()));
    assert!((l - r).norm() <= 1e-5 * l.norm(), "{l} {r}");
    let mut direct = CpuVector::Own(vec![C32::default(); H * W]);
    let mut toeplitz = CpuVector::Own(vec![C32::default(); H * W]);
    a.adjoint(&s, &ax, &mut direct).unwrap();
    a.normal(&s, &CpuVector::In(&x), &mut toeplitz).unwrap();
    let err = off(toeplitz.get(), direct.get());
    assert!(err < 2e-5, "{err}");
    let _ = s.items();
}

#[test]
fn cg_sense_nufft_is_the_dense_least_squares_solution() {
    let call = Call::new(1, 2, points(8, 1, 120), 1);
    let (x, r) = call.solve("cg_sense_nufft", &exact(2.0)).unwrap();
    let want = least_squares(&dense((H, W), &call.traj, &call.maps), &call.y, 2.0);
    let err = off(&x, &want);
    assert!(err < 1e-4, "{err}, record {r:?}");
}

#[test]
fn an_item_with_its_own_trajectory_solves_as_it_does_alone() {
    let call = Call::new(2, 2, points(9, 2, 90), 2);
    let (x, _) = call.solve("cg_sense_nufft", &exact(1.0)).unwrap();
    for i in 0..2 {
        let (one, _) = call.item(i).solve("cg_sense_nufft", &exact(1.0)).unwrap();
        assert!(x[i * H * W..(i + 1) * H * W] == one[..], "item {i}");
    }
}

#[test]
fn gridding_a_full_grid_with_unit_weights_is_the_inverse_dft() {
    let mut call = Call::new(1, 1, grid_points(), 1);
    call.maps = vec![C32::new(1.0, 0.0); H * W];
    call.weighted = true;
    let (x, _) = call
        .solve("gridding", &[("density", Meta::Str("given".into()))])
        .unwrap();
    let want = least_squares(&dense((H, W), &call.traj, &call.maps), &call.y, 0.0);
    assert!(off(&x, &want) < 1e-4, "{}", off(&x, &want));
    // Pipe-Menon on the same grid is uniform, so it gives the same image.
    call.weighted = false;
    let (pipe, _) = call.solve("gridding", &[]).unwrap();
    assert!(off(&pipe, &want) < 1e-3, "{}", off(&pipe, &want));
}

#[test]
fn l1_image_nufft_on_a_full_grid_is_the_soft_threshold_of_the_image() {
    let mut call = Call::new(1, 1, grid_points(), 1);
    call.maps = vec![C32::new(1.0, 0.0); H * W];
    let z = least_squares(&dense((H, W), &call.traj, &call.maps), &call.y, 0.0);
    let n = (H * W) as f32;
    let peak = z.iter().map(|v| v.norm()).fold(0.0, f32::max) * n;
    let lam = 0.2 * peak;
    let want: Vec<C32> = z
        .iter()
        .map(|v| v * (1.0 - lam / n / v.norm()).max(0.0))
        .collect();
    let given = [
        ("lam", Meta::Float(f64::from(lam))),
        ("lambda_scale", Meta::Str("absolute".into())),
        ("max_iter", Meta::Int(200)),
        ("tol", Meta::Float(0.0)),
    ];
    let (x, _) = call.solve("l1_image_nufft", &given).unwrap();
    assert!(off(&x, &want) < 1e-4, "{}", off(&x, &want));
    let mut given = given.to_vec();
    given.push(("wavelet", Meta::Str("haar".into())));
    given.push(("levels", Meta::Int(1)));
    given[0] = ("lam", Meta::Float(0.0));
    let (w, _) = call.solve("l1_wavelet_nufft", &given).unwrap();
    assert!(off(&w, &z) < 1e-4, "{}", off(&w, &z));
}

#[test]
fn an_item_with_all_zero_data_has_no_signal_and_a_zero_image() {
    let mut call = Call::new(2, 2, points(10, 1, 90), 1);
    call.y[..2 * 90].fill(C32::default());
    for name in ["cg_sense_nufft", "gridding", "l1_image_nufft"] {
        let given: &[(&str, Meta)] = if name.starts_with("l1") {
            &[("lam", Meta::Float(0.01))]
        } else {
            &[]
        };
        let (x, r) = call.solve(name, given).unwrap();
        assert_eq!(r[..2].iter().filter(|s| **s == 4.0).count(), 1, "{name}");
        assert!(x[..H * W].iter().all(|v| v.norm() == 0.0), "{name}");
        assert!(x[H * W..].iter().any(|v| v.norm() > 0.0), "{name}");
    }
}

#[test]
fn a_bad_trajectory_or_density_is_refused() {
    let mut call = Call::new(1, 1, points(2, 1, 40), 1);
    let e = |r: Result<(Vec<C32>, Vec<f64>)>| r.unwrap_err().to_string();
    let given = [("density", Meta::Str("given".into()))];
    assert!(e(call.solve("gridding", &given)).contains("contradict"));
    call.traj[3] = 4.0;
    assert!(e(call.solve("cg_sense_nufft", &[])).contains("[-pi, pi]"));
    call.traj_items = 3;
    assert!(e(call.solve("cg_sense_nufft", &[])).contains("trajectory"));
}

#[test]
fn the_segmented_off_resonance_operator_is_the_exact_sum_and_adjoint() {
    use super::sense_b0::{Field, SenseB0};
    let (c, m) = (coils(1, 2), 200);
    let s = CpuSpace::new(1, 2);
    let traj = points(21, 1, m);
    // 20 ms of readout and a field of +-150 Hz: three cycles of phase.
    let times: Vec<f32> = (0..m).map(|j| 0.02 * j as f32 / m as f32).collect();
    let map: Vec<f32> = (0..H * W)
        .map(|e| 150.0 * ((e / W) as f32 / 4.0 - 1.0 + (e % W) as f32 / 20.0).sin())
        .collect();
    let maps = draw(22, 2 * H * W);
    let off_grid = Off::<CpuSpace> {
        traj: &CpuWeights::In(&traj),
        items: 1,
        m,
    };
    let (map_w, times_w) = (CpuWeights::In(&map), CpuWeights::In(&times));
    let field = Field {
        map: &map_w,
        map_lead: ONE,
        times: &times_w,
        segments: 14,
    };
    let ones = vec![1.0f32; m];
    let root = (CpuWeights::In(&ones[..]), ONE);
    let stored = Some(CpuVector::In(&maps));
    let mut a = SenseB0::new(&s, c, stored, &off_grid, &field, root).unwrap();
    let (x, y) = (draw(23, H * W), draw(24, 2 * m));
    let mut ax = CpuVector::Own(vec![C32::default(); 2 * m]);
    let mut aty = CpuVector::Own(vec![C32::default(); H * W]);
    a.forward(&s, &CpuVector::In(&x), &mut ax).unwrap();
    a.adjoint(&s, &CpuVector::In(&y), &mut aty).unwrap();
    let (l, r) = (inner(ax.get(), &y), inner(&x, aty.get()));
    assert!((l - r).norm() <= 1e-5 * l.norm(), "{l} {r}");
    // The exact operator: the dense N S with exp(+i 2 pi f(r) t_j) on every entry.
    let mut exact = dense((H, W), &traj, &maps);
    for (k, row) in exact.iter_mut().enumerate() {
        let t = f64::from(times[k % m]);
        for (v, &f) in row.iter_mut().zip(&map) {
            *v *= C64::from_polar(1.0, std::f64::consts::TAU * f64::from(f) * t);
        }
    }
    let want: Vec<C32> = (exact.iter())
        .map(|row| {
            let v: C64 = row.iter().zip(&x).map(|(a, x)| a * wide(x)).sum();
            C32::new(v.re as f32, v.im as f32)
        })
        .collect();
    let err = off(ax.get(), &want);
    assert!(err < 1e-4, "{err}");
}
