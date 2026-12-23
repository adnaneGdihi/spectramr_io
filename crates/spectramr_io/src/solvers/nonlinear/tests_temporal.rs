//! `nlinv_temporal` against `nlinv` on each frame.

use super::super::check::{Shape, hard, solver};
use super::super::meta::Input;
use super::super::run_cpu::{Slices, solve};
use super::super::space::{C32, Coils, Grid, Lead};
use super::super::tests::{ONE, off};
use super::super::types::Given;
use super::tests::{phantom, run};
use crate::core::meta::Meta;

const H: usize = 24;
const W: usize = 24;

/// The images of `frames` copies of the phantom, each under its mask of `masks`.
fn series(y: &[C32], masks: &[f32], damping: f64) -> Vec<C32> {
    let frames = masks.len() / (H * W);
    let shape = Shape {
        coils: Coils {
            grid: Grid {
                items: 1,
                frames,
                h: H,
                w: W,
            },
            sets: 1,
            coils: 4,
            maps: ONE,
        },
        axes: vec![frames],
        mask: Lead { items: 1, frames },
        maps: false,
        inputs: vec![Input::Mask],
        arrays: vec![],
    };
    let given: Vec<(String, Meta)> = vec![
        ("newton_steps".into(), Meta::Int(9)),
        ("temporal_damping".into(), Meta::Float(damping)),
    ];
    let p = hard(solver("nlinv_temporal").unwrap(), &shape, &given).unwrap();
    let data: Vec<C32> = (masks.chunks(H * W))
        .flat_map(|m| (y.iter().enumerate()).map(move |(e, v)| v * m[e % (H * W)]))
        .collect();
    let slices = Slices {
        y: Given::Kspace(&data),
        maps: None,
        mask: masks,
        x_init: None,
        x_ref: None,
        arrays: vec![],
    };
    let mut image = vec![C32::new(f32::NAN, 0.0); frames * H * W];
    let mut maps = vec![C32::default(); frames * 4 * H * W];
    solve(
        "nlinv_temporal",
        &shape,
        &p,
        &slices,
        vec![&mut image, &mut maps],
        2,
    )
    .unwrap();
    image
}

#[test]
fn without_damping_every_frame_is_nlinv_and_with_it_the_reference_holds() {
    let (y, mask, _) = phantom();
    let (single, _, _) = run(&y, &mask).unwrap();
    let masks = [mask.clone(), mask.clone(), mask.clone()].concat();
    let free = series(&y, &masks, 0.0);
    for frame in free.chunks(H * W) {
        assert!(off(frame, &single) < 1e-6, "{}", off(frame, &single));
    }
    let held = series(&y, &masks, 0.9);
    assert!(held[..H * W] == free[..H * W]);
    // A penalty about the frame before is not the penalty about 0.
    assert!(off(&held[H * W..2 * H * W], &single) > 1e-3);
}
