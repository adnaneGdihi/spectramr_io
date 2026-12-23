//! `blip` on planted fingerprints and on noise, through the public solve.

use super::super::check::{Shape, hard, solver};
use super::super::meta::Input;
use super::super::methods::{STATS, Stat};
use super::super::run_cpu::{Data, Slices, solve};
use super::super::space::{C32, Coils, Given, Grid, Lead, Space};
use super::super::space_cpu::{CpuSpace, CpuVector};
use crate::core::meta::Meta;

const PLANE: (usize, usize) = (24, 24);
const HW: usize = 576;
const T: usize = 40;
const T1: [f32; 8] = [100.0, 180.0, 300.0, 450.0, 700.0, 1000.0, 1500.0, 2500.0];

/// A uniform draw in (0, 1) from a counter.
fn uniform(n: u64) -> f64 {
    let mut z = n.wrapping_add(1).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    (((z ^ (z >> 31)) >> 11) as f64 + 0.5) / (1u64 << 53) as f64
}

fn atoms() -> Vec<C32> {
    T1.iter()
        .flat_map(|&t1| {
            (0..T).map(move |e| {
                let t = 30.0 + 60.0 * e as f32;
                C32::from_polar(1.0, 0.13 * e as f32) * (1.0 - 2.0 * (-t / t1).exp())
            })
        })
        .collect()
}

fn atom_of(px: usize) -> usize {
    (px / 24 / 6 + px % 24 / 6) % 8
}

fn inside(px: usize) -> bool {
    let (y, x) = (px / 24, px % 24);
    (4..20).contains(&y) && (4..20).contains(&x)
}

fn mask(keep: f64) -> Vec<f32> {
    (0..T * HW)
        .map(|k| f32::from(u8::from(uniform(k as u64) < keep)))
        .collect()
}

/// `M F x` of the planted series.
fn planted(mask: &[f32]) -> Vec<C32> {
    let d = atoms();
    let x: Vec<C32> = (0..T * HW)
        .map(|k| {
            let (e, px) = (k / HW, k % HW);
            match inside(px) {
                true => C32::new(2.0, 1.0) * d[atom_of(px) * T + e],
                false => C32::default(),
            }
        })
        .collect();
    let s = CpuSpace::new(1, 2);
    let (mut y, mut tmp) = (CpuVector::Own(x), s.vector(T * HW).unwrap());
    s.fft2c(PLANE, false, &mut y, &mut tmp).unwrap();
    y.get().iter().zip(mask).map(|(y, &m)| y * m).collect()
}

fn noise(scale: f32, seed: u64) -> Vec<C32> {
    (0..T * HW)
        .map(|k| {
            let at = seed + 2 * k as u64;
            let r = (-uniform(at).ln()).sqrt() as f32;
            C32::from_polar(scale * r, std::f32::consts::TAU * uniform(at + 1) as f32)
        })
        .collect()
}

/// `image, parameters, m0, match, valid` and the record of `items` problems.
fn blip(y: &[C32], mask: &[f32], items: usize) -> (Vec<Vec<C32>>, Vec<f64>) {
    let grid = Grid {
        items,
        frames: T,
        h: PLANE.0,
        w: PLANE.1,
    };
    let lead = Lead {
        items: 1,
        frames: T,
    };
    let shape = Shape {
        coils: Coils {
            grid,
            sets: 1,
            coils: 1,
            maps: Lead {
                items: 1,
                frames: 1,
            },
        },
        axes: vec![T],
        mask: lead,
        maps: false,
        inputs: vec![Input::Mask],
        arrays: vec![
            ("dictionary".into(), vec![8, T]),
            ("table".into(), vec![8, 1]),
        ],
    };
    let (d, m) = (atoms(), solver("blip").unwrap());
    let p = hard(m, &shape, &[] as &[(String, Meta)]).unwrap();
    let a = Slices {
        y: Given::Kspace(y),
        maps: None,
        mask,
        x_init: None,
        x_ref: None,
        arrays: vec![Data::Complex(&d), Data::Real(&T1)],
    };
    let mut out: Vec<Vec<C32>> = m
        .output_dims(&shape, &p)
        .unwrap()
        .iter()
        .map(|d| vec![C32::default(); items * d.iter().product::<usize>()])
        .collect();
    let views = out.iter_mut().map(|v| &mut v[..]).collect();
    let record = solve("blip", &shape, &p, &a, views, 2).unwrap();
    (out, record)
}

#[test]
fn planted_fingerprints_are_recovered_from_half_of_kspace() {
    let m = mask(0.5);
    let (out, record) = blip(&planted(&m), &m, 1);
    for px in (0..HW).filter(|&p| inside(p)) {
        assert_eq!(out[1][px].re, T1[atom_of(px)], "pixel {px}");
        assert!(
            (out[2][px] - C32::new(2.0, 1.0)).norm() < 1e-3,
            "{}",
            out[2][px]
        );
        assert_eq!(out[4][px].re, 1.0);
    }
    for px in (0..HW).filter(|&p| !inside(p)) {
        assert!(out[4][px].re == 0.0 && out[1][px].re.is_nan() && out[2][px].re.is_nan());
    }
    let at = |k: Stat| record[k as usize * record.len() / STATS.len()];
    assert!(at(Stat::DataResidual) < 1e-3, "{}", at(Stat::DataResidual));
}

#[test]
fn noise_alone_is_not_valid_at_any_scale() {
    for (scale, keep) in [(1e-6, 0.5), (1.0, 1.0), (1e6, 0.25)] {
        let m = mask(keep);
        let y: Vec<C32> = noise(scale, 7)
            .iter()
            .zip(&m)
            .map(|(n, &m)| n * m)
            .collect();
        let (out, _) = blip(&y, &m, 1);
        let passed = out[4].iter().filter(|v| v.re > 0.0).count();
        assert!(passed <= HW / 200, "{passed} of {HW} at {scale:e}, {keep}");
    }
}

#[test]
fn an_item_is_solved_alone_or_in_a_batch_alike() {
    let m = mask(0.5);
    let clean = planted(&m);
    let noisy: Vec<C32> = clean
        .iter()
        .zip(noise(0.05, 11))
        .zip(&m)
        .map(|((c, n), &m)| c + n * m)
        .collect();
    let both = blip(&[clean, noisy.clone()].concat(), &m, 2).0;
    let one = blip(&noisy, &m, 1).0;
    for (b, o) in both.iter().zip(&one) {
        let tail = &b[b.len() / 2..];
        let bits = |z: &C32| (z.re.to_bits(), z.im.to_bits());
        assert!(tail.iter().zip(o).all(|(a, b)| bits(a) == bits(b)));
    }
}
