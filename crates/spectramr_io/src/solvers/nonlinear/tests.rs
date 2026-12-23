//! The NLINV model's derivative and adjoint, and nlinv and enlive on coil data with a known image.

use super::super::check::{Shape, hard, solver};
use super::super::meta::Input;
use super::super::ops::NonlinOp;
use super::super::run_cpu::{Slices, solve};
use super::super::space::{C32, Coils, Grid, Lead, Space, num};
use super::super::space_cpu::{CpuSpace, CpuVector, CpuWeights};
use super::super::tests::{ONE, draw, inner, off};
use super::super::types::Given;
use super::model::{Nlinv, Planes};
use crate::core::error::Result;
use crate::core::meta::Meta;
use crate::kernels::fft::{Dir, fft2c};

const H: usize = 24;
const W: usize = 24;

#[test]
fn the_jacobian_has_a_second_order_remainder_and_its_adjoint() {
    let p = Planes {
        items: 1,
        sets: 2,
        coils: 3,
        h: 8,
        w: 6,
    };
    let s = CpuSpace::new(1, 1);
    let mask: Vec<f32> = draw(3, p.hw())
        .iter()
        .map(|z| f32::from(u8::from(z.re > 0.0)))
        .collect();
    let w = p.sobolev(2.0, 4.0);
    let mut g = Nlinv::new(&s, p, (CpuWeights::In(&mask), ONE), &w).unwrap();
    let n = g.unknowns_len();
    let (u, d, r) = (draw(1, n), draw(2, n), draw(4, g.data_len()));
    let m = g.data_len();
    let zero = || CpuVector::Own(vec![C32::default(); m]);
    let (mut f0, mut jd) = (zero(), zero());
    g.linearise(&s, &CpuVector::In(&u)).unwrap();
    g.apply(&s, &CpuVector::In(&u), &mut f0).unwrap();
    g.jvp(&s, &CpuVector::In(&d), &mut jd).unwrap();
    let mut jr = CpuVector::Own(vec![C32::default(); n]);
    g.vjp(&s, &CpuVector::In(&r), &mut jr).unwrap();
    let (a, b) = (inner(jd.get(), &r), inner(&d, jr.get()));
    assert!((a - b).norm() <= 1e-5 * a.norm(), "{a} {b}");
    let remainder = |g: &mut Nlinv<CpuSpace>, e: f32| {
        let moved: Vec<C32> = u.iter().zip(&d).map(|(u, d)| u + d * e).collect();
        let mut f = zero();
        g.apply(&s, &CpuVector::Own(moved), &mut f).unwrap();
        let first: Vec<C32> = (f0.get().iter().zip(jd.get()))
            .map(|(f, j)| f + j * e)
            .collect();
        off(f.get(), &first)
    };
    let (one, half) = (remainder(&mut g, 0.1), remainder(&mut g, 0.05));
    assert!((3.5..4.5).contains(&(one / half)), "{one} {half}");
    let _ = s
        .scalars(0.0)
        .map(|v| s.map(super::super::space::Op::Add, num(0.0), num(0.0), &v));
}

/// A disc seen by four smooth coils, every second line outside the central 8, one item.
fn phantom() -> (Vec<C32>, Vec<f32>, Vec<f32>) {
    let at = |e: usize| {
        let (r, c) = (e / W, e % W);
        ((r as f32 - 12.0) / 12.0, (c as f32 - 12.0) / 12.0)
    };
    let truth: Vec<f32> = (0..H * W)
        .map(|e| {
            let (r, c) = at(e);
            f32::from(u8::from(r * r + c * c < 0.5)) + 0.5 * f32::from(u8::from(r.abs() < 0.2))
        })
        .collect();
    let mask: Vec<f32> = (0..H * W)
        .map(|e| f32::from(u8::from((e % W) % 2 == 0 || (e % W).abs_diff(W / 2) < 5)))
        .collect();
    let mut y = Vec::new();
    for j in 0..4 {
        let t = j as f32 * std::f32::consts::FRAC_PI_2;
        let mut coil: Vec<C32> = (0..H * W)
            .map(|e| {
                let (r, c) = at(e);
                let d = (r - t.cos()).powi(2) + (c - t.sin()).powi(2);
                C32::from_polar((-d / 3.0).exp(), 0.4 * j as f32 + 0.3 * r) * truth[e]
            })
            .collect();
        fft2c(&mut coil, (H, W, 1), Dir::Forward, 1).unwrap();
        y.extend(coil.iter().zip(&mask).map(|(v, m)| v * m));
    }
    (y, mask, truth)
}

fn run(name: &str, y: &[C32], mask: &[f32], sets: usize) -> Result<(Vec<C32>, Vec<C32>, Vec<f64>)> {
    let items = y.len() / (4 * H * W);
    let shape = Shape {
        coils: Coils {
            grid: Grid {
                items,
                frames: 1,
                h: H,
                w: W,
            },
            sets: 1,
            coils: 4,
            maps: Lead {
                items: 1,
                frames: 1,
            },
        },
        axes: vec![],
        mask: ONE,
        maps: false,
        inputs: vec![Input::Mask],
        arrays: vec![],
    };
    let given: Vec<(String, Meta)> = vec![("newton_steps".into(), Meta::Int(9))];
    let p = hard(solver(name)?, &shape, &given)?;
    let slices = Slices {
        y: Given::Kspace(y),
        maps: None,
        mask,
        x_init: None,
        x_ref: None,
        arrays: vec![],
    };
    let mut image = vec![C32::new(f32::NAN, 0.0); items * sets * H * W];
    let mut maps = vec![C32::default(); items * sets * 4 * H * W];
    let r = solve(name, &shape, &p, &slices, vec![&mut image, &mut maps], 2)?;
    Ok((image, maps, r))
}

/// The error of the magnitude after the best real factor, inside the object.
fn against(image: &[C32], truth: &[f32]) -> f64 {
    let pick: Vec<(f64, f64)> = (image.iter().zip(truth))
        .filter(|(_, t)| **t > 0.0)
        .map(|(x, t)| (f64::from(x.norm()), f64::from(*t)))
        .collect();
    let a: f64 =
        pick.iter().map(|(x, t)| x * t).sum::<f64>() / pick.iter().map(|(x, _)| x * x).sum::<f64>();
    let e: f64 = pick.iter().map(|(x, t)| (a * x - t).powi(2)).sum();
    (e / pick.iter().map(|(_, t)| t * t).sum::<f64>()).sqrt()
}

#[test]
fn nlinv_finds_the_image_its_coils_and_keeps_batch_items_apart() {
    let (y, mask, truth) = phantom();
    let (image, maps, r) = run("nlinv", &y, &mask, 1).unwrap();
    // The image is object times coil root-sum-of-squares, the maps the coils over that root.
    let root: Vec<f32> = (0..H * W)
        .map(|e| {
            (0..4)
                .map(|j| {
                    let t = j as f32 * std::f32::consts::FRAC_PI_2;
                    let (r, c) = ((e / W) as f32 / 12.0 - 1.0, (e % W) as f32 / 12.0 - 1.0);
                    (-2.0 * ((r - t.cos()).powi(2) + (c - t.sin()).powi(2)) / 3.0).exp()
                })
                .sum::<f32>()
                .sqrt()
                * truth[e]
        })
        .collect();
    let err = against(&image, &root);
    // `bart nlinv -i 9` measures 0.0547 on this phantom (8 steps 0.093, zero filled 0.089).
    assert!((err - 0.0547).abs() < 1e-3, "{err}, record {r:?}");
    let power: f32 = (0..4).map(|j| maps[j * H * W + 300].norm_sqr()).sum();
    assert!((power - 1.0).abs() < 1e-4, "{power}");
    let two = [y.clone(), y.iter().map(|v| v * 3.0).collect()].concat();
    let (both, _, _) = run("nlinv", &two, &mask, 1).unwrap();
    assert!(both[..H * W] == image[..]);
    let tripled: Vec<C32> = image.iter().map(|v| v * 3.0).collect();
    assert!(off(&both[H * W..], &tripled) < 1e-4);
}

#[test]
fn enlive_orthogonalises_its_map_sets() {
    let (y, mask, truth) = phantom();
    let (image, maps, _) = run("enlive", &y, &mask, 2).unwrap();
    // One set explains data one set made: the second stays small.
    let size = |x: &[C32]| x.iter().map(|v| v.norm_sqr()).sum::<f32>();
    assert!(size(&image[H * W..]) < 0.05 * size(&image[..H * W]));
    assert!(against(&image[..H * W], &truth) < 0.3);
    assert!(maps.iter().all(|v| v.re.is_finite() && v.im.is_finite()));
}

#[test]
fn nlinv_refuses_maps() {
    let shape_has_maps = solver("nlinv").map(|m| m.takes(Input::Maps)).unwrap();
    assert!(!shape_has_maps);
}
