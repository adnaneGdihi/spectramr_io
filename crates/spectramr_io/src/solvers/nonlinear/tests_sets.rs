//! jsense on coils it can represent exactly, and enlive on data one map per coil cannot.

use super::super::check::{Shape, hard, solver};
use super::super::meta::Input;
use super::super::methods::Stat;
use super::super::run_cpu::{Slices, solve};
use super::super::space::{C32, Coils, Grid, Lead};
use super::super::tests::{ONE, off};
use super::super::types::Given;
use crate::core::meta::Meta;
use crate::kernels::fft::{Dir, fft2c};

const H: usize = 32;
const W: usize = 24;
const COILS: usize = 4;

/// `(u, v)` in `[-1, 1)` of pixel `e`.
fn at(e: usize) -> (f32, f32) {
    let t = |i: usize, n: usize| 2.0 * i as f32 / n as f32 - 1.0;
    (t(e / W, H), t(e % W, W))
}

/// Coil `j`'s map: a polynomial of degree 2.
fn map(j: usize, e: usize) -> C32 {
    let (u, v) = at(e);
    match j {
        0 => C32::new(1.0 + 0.5 * v, 0.0),
        1 => C32::new(1.0 - 0.5 * v, 0.0),
        2 => C32::new(1.0, 0.4 * u),
        _ => C32::new(0.8 - 0.3 * u * v, 0.2 * u * u),
    }
}

fn disc(e: usize, row: f32, col: f32) -> f32 {
    let (u, v) = at(e);
    f32::from(u8::from((u - row).powi(2) + (v - col).powi(2) < 0.3))
}

fn kspace(coil_images: &[C32]) -> Vec<C32> {
    let mut k = coil_images.to_vec();
    for plane in k.chunks_mut(H * W) {
        fft2c(plane, (H, W, 1), Dir::Forward, 1).unwrap();
    }
    k
}

/// The coil images `sum_m c_m rho_m` of `name`'s outputs, and its data residual.
fn fitted(name: &str, y: &[C32], sets: usize, params: &[(&str, i64)]) -> (Vec<C32>, f64) {
    let shape = Shape {
        coils: Coils {
            grid: Grid {
                items: 1,
                frames: 1,
                h: H,
                w: W,
            },
            sets: 1,
            coils: COILS,
            maps: Lead::ONE,
        },
        axes: vec![],
        mask: ONE,
        maps: false,
        inputs: vec![Input::Mask],
        arrays: vec![],
    };
    let given: Vec<(String, Meta)> = (params.iter())
        .map(|(k, v)| ((*k).into(), Meta::Int(*v)))
        .collect();
    let p = hard(solver(name).unwrap(), &shape, &given).unwrap();
    let mask = vec![1.0; H * W];
    let slices = Slices {
        y: Given::Kspace(y),
        maps: None,
        mask: &mask,
        x_init: None,
        x_ref: None,
        arrays: vec![],
    };
    let mut image = vec![C32::new(f32::NAN, 0.0); sets * H * W];
    let mut maps = vec![C32::default(); sets * COILS * H * W];
    let mut coil_rss = vec![C32::default(); H * W];
    let mut out = vec![&mut image[..], &mut maps[..]];
    if name == "enlive" {
        out.push(&mut coil_rss);
    }
    let r = solve(name, &shape, &p, &slices, out, 2).unwrap();
    let x = (0..COILS * H * W)
        .map(|n| {
            let (j, e) = (n / (H * W), n % (H * W));
            (0..sets)
                .map(|m| maps[(m * COILS + j) * H * W + e] * image[m * H * W + e])
                .sum()
        })
        .collect();
    (x, r[Stat::DataResidual as usize])
}

#[test]
fn jsense_recovers_polynomial_coils_from_full_sampling() {
    let truth: Vec<C32> = (0..COILS * H * W)
        .map(|n| {
            let (j, e) = (n / (H * W), n % (H * W));
            let (u, v) = at(e);
            map(j, e) * ((-3.0 * (u * u + v * v)).exp() + 0.5 * disc(e, 0.0, 0.2))
        })
        .collect();
    let params = [("poly_order", 2), ("centre", 12), ("outer_iterations", 30)];
    let (x, residual) = fitted("jsense", &kspace(&truth), 1, &params);
    let err = off(&x, &truth);
    assert!(err < 2e-3 && residual < 2e-3, "{err} {residual}");
}

#[test]
fn every_added_set_of_enlive_explains_more_of_two_overlapping_maps() {
    // Two objects seen through different coil orders, as in a fold-over.
    let both: Vec<C32> = (0..COILS * H * W)
        .map(|n| {
            let (j, e) = (n / (H * W), n % (H * W));
            map(j, e) * disc(e, -0.2, 0.0) + map(COILS - 1 - j, e) * disc(e, 0.3, 0.1)
        })
        .collect();
    let y = kspace(&both);
    let at = |name, sets, more: &[(&str, i64)]| {
        let params = [&[("newton_steps", 11)], more].concat();
        fitted(name, &y, sets, &params).1
    };
    let one = at("nlinv", 1, &[]);
    let two = at("enlive", 2, &[]);
    let three = at("enlive", 3, &[("sets", 3)]);
    assert!(three < two && two < one, "{one} {two} {three}");
}
