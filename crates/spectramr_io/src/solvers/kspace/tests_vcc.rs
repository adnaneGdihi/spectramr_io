//! `vcc` and `vcc_maps` on synthetic coil data: the index rule against the DFT's own symmetry, the
//! refusals, and a problem only the doubled coils determine.

use super::augment::{Ops, mirrored};
use crate::core::meta::Meta;
use crate::solvers::check::{Shape, hard, solver};
use crate::solvers::meta::Input;
use crate::solvers::run_cpu::{Slices, solve};
use crate::solvers::space::{C32, Coils, Given, Grid, Lead, Space};
use crate::solvers::space_cpu::{CpuSpace, CpuVector};
use crate::solvers::tests::{draw, off};

const ONE: Lead = Lead {
    items: 1,
    frames: 1,
};

fn shape(items: usize, coils: usize, (h, w): (usize, usize), maps: bool) -> Shape {
    let grid = Grid {
        items,
        frames: 1,
        h,
        w,
    };
    Shape {
        coils: Coils {
            grid,
            sets: 1,
            coils,
            maps: ONE,
        },
        mask: ONE,
        maps,
        inputs: vec![Input::Mask],
        axes: vec![],
        arrays: vec![],
    }
}

/// `conj(F x)` at `-k` is `F conj(x)`, on even and odd grids: what fixes the index of `-k`.
#[test]
fn the_virtual_coil_is_the_transform_of_the_conjugate_image() {
    for (h, w) in [(8, 7), (9, 6)] {
        let (items, coils) = (2, 3);
        let n = items * coils * h * w;
        let s = CpuSpace::new(items, 2);
        let x = draw(3, n);
        let mut tmp = s.vector(coils * h * w).unwrap();
        let mut k = CpuVector::Own(x.clone());
        s.fft2c((h, w), false, &mut k, &mut tmp).unwrap();
        let mut both = s.vector(2 * coils * h * w).unwrap();
        s.conjugate_coils(coils, (h, w), true, &k, &mut both)
            .unwrap();
        let mut c = CpuVector::Own(x.iter().map(|z| z.conj()).collect());
        s.fft2c((h, w), false, &mut c, &mut tmp).unwrap();
        for item in 0..items {
            let (half, at) = (coils * h * w, item * coils * h * w);
            let out = &both.get()[2 * at..2 * at + 2 * half];
            assert_eq!(out[..half], k.get()[at..at + half]);
            let err = off(&out[half..], &c.get()[at..at + half]);
            assert!(err < 1e-5, "{h} x {w}: {err}");
        }
    }
    assert_eq!((mirrored(0, 8), mirrored(4, 8), mirrored(0, 7)), (0, 4, 6));
}

const H: usize = 24;
const W: usize = 32;
const C: usize = 1;

/// Every 2nd column and the 9 about the centre, its own mirror.
fn lines() -> Vec<f32> {
    (0..H * W)
        .map(|e| {
            f32::from(u8::from(
                (e % W).is_multiple_of(2) || (12..21).contains(&(e % W)),
            ))
        })
        .collect()
}

/// One coil of phase `pi x / W`, so that the two pixels that alias at R = 2 are a quarter turn
/// apart, the image and its k-space where measured. The image is real, a blob or rough, times
/// `turn` phase cycles across the width that the maps do not hold.
fn problem(turn: f32, rough: bool) -> (Vec<C32>, Vec<C32>, Vec<C32>) {
    let maps: Vec<C32> = (0..H * W)
        .map(|e| C32::from_polar(1.0, std::f32::consts::PI * (e % W) as f32 / W as f32))
        .collect();
    let noise = draw(7, H * W);
    let image: Vec<C32> = (0..H * W)
        .map(|e| {
            let y = (e / W) as f32 / H as f32 - 0.5;
            let x = (e % W) as f32 / W as f32 - 0.5;
            let blob = |cy: f32, cx: f32| (-30.0 * ((y - cy).powi(2) + (x - cx).powi(2))).exp();
            let v = if rough {
                0.2 + noise[e].re.abs()
            } else {
                blob(0.1, -0.15) + 0.7 * blob(-0.15, 0.2)
            };
            C32::from_polar(v, std::f32::consts::TAU * turn * x)
        })
        .collect();
    let s = CpuSpace::new(1, 1);
    let mut coil = CpuVector::Own(maps.iter().zip(&image).map(|(a, b)| a * b).collect());
    let mut tmp = s.vector(H * W).unwrap();
    s.fft2c((H, W), false, &mut coil, &mut tmp).unwrap();
    let y = (coil.get().iter().zip(lines()))
        .map(|(v, m)| v * m)
        .collect();
    (y, maps, image)
}

/// What `vcc_maps` asks its caller to state.
const SMOOTH: (&str, Meta) = ("smooth_phase", Meta::Bool(true));

/// `(kspace, maps, phase)` of `vcc_maps`.
fn augmented(
    y: &[C32],
    maps: &[C32],
    mask: &[f32],
    given: &[(&str, Meta)],
) -> crate::core::error::Result<(Vec<C32>, Vec<C32>, Vec<C32>)> {
    let items = y.len() / (C * H * W);
    let shape = shape(items, C, (H, W), true);
    let given: Vec<(String, Meta)> = (given.iter().chain(&[SMOOTH]))
        .map(|(k, v)| (k.to_string(), v.clone()))
        .collect();
    let p = hard(solver("vcc_maps")?, &shape, &given)?;
    let nan = C32::new(f32::NAN, 1.0);
    let (mut k, mut s, mut phase) = (
        vec![nan; 2 * y.len()],
        vec![nan; 2 * y.len()],
        vec![nan; items * H * W],
    );
    let a = Slices {
        y: Given::Kspace(y),
        maps: Some(maps),
        mask,
        x_init: None,
        x_ref: None,
        arrays: vec![],
    };
    solve(
        "vcc_maps",
        &shape,
        &p,
        &a,
        vec![&mut k, &mut s, &mut phase],
        2,
    )?;
    Ok((k, s, phase))
}

/// CG-SENSE of one item's `coils`, mu = 0.
fn sense(y: &[C32], maps: &[C32], mask: &[f32]) -> Vec<C32> {
    let coils = y.len() / (H * W);
    let shape = shape(1, coils, (H, W), true);
    let given: Vec<(String, Meta)> = [("mu", Meta::Float(0.0)), ("max_iter", Meta::Int(200))]
        .into_iter()
        .map(|(k, v)| (k.to_string(), v))
        .collect();
    let p = hard(solver("cg_sense").unwrap(), &shape, &given).unwrap();
    let mut x = vec![C32::new(f32::NAN, 1.0); H * W];
    let a = Slices {
        y: Given::Kspace(y),
        maps: Some(maps),
        mask,
        x_init: None,
        x_ref: None,
        arrays: vec![],
    };
    solve("cg_sense", &shape, &p, &a, vec![&mut x], 1).unwrap();
    x
}

/// One coil at R = 2 leaves two pixels per equation; the virtual coil gives the second one.
#[test]
fn a_real_image_is_recovered_only_with_the_virtual_coils() {
    let (y, maps, image) = problem(0.0, true);
    let given = [("phase", Meta::Str("maps".into()))];
    let (k, s, phase) = augmented(&y, &maps, &lines(), &given).unwrap();
    assert!(phase.iter().all(|z| *z == C32::new(1.0, 0.0)));
    assert_eq!(s[..H * W], maps[..]);
    let plain = off(&sense(&y, &maps, &lines()), &image);
    let doubled = off(&sense(&k, &s, &lines()), &image);
    assert!(doubled < 1e-3 && plain > 0.1, "{doubled} {plain}");
}

#[test]
fn a_phase_the_maps_do_not_hold_is_refused_or_estimated() {
    let (y, maps, _) = problem(1.0, false);
    let held = [("phase", Meta::Str("maps".into()))];
    let t = augmented(&y, &maps, &lines(), &held)
        .unwrap_err()
        .to_string();
    assert!(
        t.contains("vcc_maps") && t.contains("max_phase_residual"),
        "{t}"
    );
    let (_, s, phase) = augmented(&y, &maps, &lines(), &[]).unwrap();
    for e in 0..H * W {
        assert!((phase[e].norm() - 1.0).abs() < 1e-5);
        let want = maps[e] * phase[e];
        assert!((s[e] - want).norm() < 1e-5 && (s[H * W + e] - want.conj()).norm() < 1e-5);
    }
}

#[test]
fn an_item_has_the_same_bits_alone_and_in_a_batch() {
    let (a, maps, _) = problem(0.2, false);
    let (b, ..) = problem(0.0, false);
    let y = [a.clone(), b.clone()].concat();
    let (k, s, phase) = augmented(&y, &maps, &lines(), &[]).unwrap();
    for (i, one) in [a, b].iter().enumerate() {
        let alone = augmented(one, &maps, &lines(), &[]).unwrap();
        let n = one.len();
        assert_eq!(alone.0, k[2 * i * n..2 * (i + 1) * n]);
        assert_eq!(alone.1, s[2 * i * n..2 * (i + 1) * n]);
        assert_eq!(alone.2, phase[i * H * W..(i + 1) * H * W]);
    }
}

#[test]
fn a_mask_that_is_not_its_mirror_and_a_missing_calibration_are_refused() {
    let (y, maps, _) = problem(0.0, false);
    // Columns 1, 5, 9, ...: their mirrors are 3, 7, 11, ...
    let shifted: Vec<f32> = (0..H * W)
        .map(|e| f32::from(u8::from((e % W) % 4 == 1 || (12..20).contains(&(e % W)))))
        .collect();
    let t = augmented(&y, &maps, &shifted, &[]).unwrap_err().to_string();
    assert!(t.contains("mirrored mask"), "{t}");
    let narrow: Vec<f32> = (0..H * W)
        .map(|e| {
            f32::from(u8::from(
                (e % W).is_multiple_of(2) || (15..18).contains(&(e % W)),
            ))
        })
        .collect();
    let t = augmented(&y, &maps, &narrow, &[]).unwrap_err().to_string();
    assert!(t.contains("too few"), "{t}");
    let mut s = shape(1, 1, (H, W), false);
    s.inputs = vec![Input::Mask];
    let smooth = [(SMOOTH.0.to_string(), SMOOTH.1)];
    let t = hard(solver("vcc_maps").unwrap(), &s, &smooth)
        .unwrap_err()
        .to_string();
    assert!(t.contains("requires maps"), "{t}");
    // Never assumed: without the statement, or with its opposite, the call is refused.
    let s = shape(1, C, (H, W), true);
    for given in [vec![], vec![(SMOOTH.0.to_string(), Meta::Bool(false))]] {
        let t = hard(solver("vcc_maps").unwrap(), &s, &given)
            .unwrap_err()
            .to_string();
        assert!(t.contains("smooth_phase"), "{t}");
    }
}
