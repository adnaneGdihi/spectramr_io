//! The field methods against volumes whose answer is known in closed form.

use super::*;
use crate::core::meta::Meta;
use crate::solvers::check::{Shape, hard, solver};
use crate::solvers::run_cpu::{Slices, solve};
use crate::solvers::space::C32;
use crate::solvers::space_cpu::{CpuSpace, CpuVector, CpuWeights};
use std::f64::consts::PI;

#[path = "tests_background.rs"]
mod background_tests;
#[path = "tests_certificate.rs"]
mod certificate_tests;
#[path = "tests_qsm.rs"]
mod qsm_tests;
#[path = "tests_unwrap.rs"]
mod unwrap_tests;

pub fn shape(items: usize, [d, h, w]: Dims, inputs: Vec<Input>, coupled: bool) -> Shape {
    Shape {
        coils: Coils {
            grid: Grid {
                items: if coupled { items } else { items * d },
                frames: if coupled { d } else { 1 },
                h,
                w,
            },
            sets: 1,
            coils: 1,
            maps: Lead {
                items: 1,
                frames: 1,
            },
        },
        axes: if coupled { vec![d] } else { vec![] },
        mask: Lead {
            items: 1,
            frames: 1,
        },
        maps: false,
        inputs,
        arrays: vec![],
    }
}

/// Every output and the record of `name`, the mask shared by the items and planes (all ones).
pub fn run_one(
    name: &str,
    s: &Shape,
    y: &[C32],
    mask: Option<&[f32]>,
    opts: &[(&str, Meta)],
) -> Result<(Vec<Vec<C32>>, Vec<f64>)> {
    let opts: Vec<_> = opts
        .iter()
        .map(|(k, v)| (k.to_string(), v.clone()))
        .collect();
    let mut s = s.clone();
    let plane = s.coils.grid.plane();
    let ones = vec![1.0f32; plane];
    let mask = mask.unwrap_or(&ones);
    s.mask = Lead {
        items: 1,
        frames: (mask.len() / plane).max(1),
    };
    let m = solver(name)?;
    let p = hard(m, &s, &opts)?;
    let dims = m.output_dims(&s, &p)?;
    let mut out: Vec<Vec<C32>> = dims
        .iter()
        .map(|d| vec![C32::default(); s.coils.grid.items * d.iter().product::<usize>()])
        .collect();
    let a = Slices {
        y: y.into(),
        maps: None,
        mask,
        x_init: None,
        x_ref: None,
        arrays: vec![],
    };
    let stats = solve(
        name,
        &s,
        &p,
        &a,
        out.iter_mut().map(|v| &mut v[..]).collect(),
        2,
    )?;
    Ok((out, stats))
}

pub fn draw(seed: u64, n: usize) -> Vec<C32> {
    let mut v = vec![0f32; 2 * n];
    (crate::rng::Stream::from_owner_seed(seed).fill_normal_f32(0, &mut v)).unwrap();
    v.as_chunks::<2>()
        .0
        .iter()
        .map(|p| C32::new(p[0], p[1]))
        .collect()
}

/// `cos(2 pi (kz z/d + ky y/h + kx x/w))`, a single pair of frequencies.
pub fn wave([d, h, w]: Dims, k: [i32; 3]) -> Vec<C32> {
    let mut out = Vec::with_capacity(d * h * w);
    for z in 0..d {
        for y in 0..h {
            for x in 0..w {
                let t = f64::from(k[0]) * z as f64 / d as f64
                    + f64::from(k[1]) * y as f64 / h as f64
                    + f64::from(k[2]) * x as f64 / w as f64;
                out.push(C32::new((2.0 * PI * t).cos() as f32, 0.0));
            }
        }
    }
    out
}

pub fn max_off(a: &[C32], b: &[C32]) -> f64 {
    a.iter()
        .zip(b)
        .map(|(a, b)| f64::from((a - b).norm()))
        .fold(0.0, f64::max)
}

#[test]
fn every_row_solves_each_item_of_a_batch_alone() {
    let d = [8, 10, 12];
    let n: usize = d.iter().product();
    for m in super::SOLVERS {
        let coupled = !m.coupled.is_empty();
        let planes = if coupled { d } else { [1, d[0] * d[1], d[2]] };
        let y: Vec<C32> = draw(11, 2 * n)
            .iter()
            .map(|v| match m.name.starts_with("unwrap") {
                true => *v,
                false => C32::new(v.re, 0.0),
            })
            .collect();
        let voxel = ["voxel_z", "voxel_y", "voxel_x"].map(|v| (v, Meta::Float(1.0)));
        let mut o: Vec<(&str, Meta)> = Vec::new();
        if ["qsm_tkd", "qsm_l2", "pdf", "vsharp"].contains(&m.name) {
            o.extend(voxel);
        }
        match m.name {
            "qsm_l2" => o.push(("beta", Meta::Float(0.1))),
            "vsharp" => o.push(("radii", Meta::List(vec![Meta::Int(2)]))),
            "pc_unwrap" => o.push(("venc", Meta::Float(1.0))),
            _ => {}
        }
        let plane = planes[1] * planes[2];
        let mask: Vec<f32> = (0..if coupled { n } else { plane })
            .map(|v| f32::from(u8::from((2..10).contains(&(v % d[2])))))
            .collect();
        let run = |items: usize, y: &[C32]| {
            let s = shape(items, planes, vec![Input::Mask], coupled);
            run_one(m.name, &s, y, Some(&mask), &o).unwrap_or_else(|e| panic!("{}: {e}", m.name))
        };
        let (two, _) = run(2, &y);
        for i in 0..2 {
            let (one, _) = run(1, &y[i * n..][..n]);
            for (a, b) in two.iter().zip(&one) {
                let each = a.len() / 2;
                assert_eq!(&a[i * each..][..each], &b[..], "{} item {i}", m.name);
            }
        }
    }
}
