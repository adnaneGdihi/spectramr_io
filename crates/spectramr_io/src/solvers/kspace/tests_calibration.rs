//! `grappa` on separate calibration data (TGRAPPA).

use super::tests::{H, W, inside, lines, predictable, run, shape};
use crate::core::error::Result;
use crate::core::meta::Meta;
use crate::solvers::check::{hard, solver};
use crate::solvers::run_cpu::{Data, Slices, solve};
use crate::solvers::space::{C32, Given};
use crate::solvers::tests::off;

const C: usize = 4;

fn calibrated(
    y: &[C32],
    mask: &[f32],
    (calibration, dims): (&[C32], [usize; 4]),
    lam: f64,
) -> Result<Vec<C32>> {
    let mut s = shape(y.len() / (C * H * W), mask.len() / (H * W));
    s.arrays = vec![("calibration".into(), dims.to_vec())];
    let p = hard(solver("grappa")?, &s, &[("lam".into(), Meta::Float(lam))])?;
    let mut x = vec![C32::new(f32::NAN, 1.0); y.len()];
    let a = Slices {
        y: Given::Kspace(y),
        maps: None,
        mask,
        x_init: None,
        x_ref: None,
        arrays: vec![Data::Complex(calibration)],
    };
    solve("grappa", &s, &p, &a, vec![&mut x], 2)?;
    Ok(x)
}

/// Every second column, the even ones of frame 0 and the odd ones of frame 1.
fn interleaved() -> Vec<f32> {
    (0..2 * H * W)
        .map(|e| f32::from(u8::from(e % W % 2 == e / (H * W))))
        .collect()
}

/// No frame has a calibration block; their sum is fully sampled and every missing sample is a
/// combination of its neighbours, so the frames come back as they were.
#[test]
fn interleaved_frames_are_recovered_from_their_average() {
    let truth = predictable(5);
    let (mask, both) = (interleaved(), truth.repeat(2));
    let y: Vec<C32> = (both.iter().enumerate())
        .map(|(e, v)| v * mask[e / (C * H * W) * H * W + e % (H * W)])
        .collect();
    let mean: Vec<C32> = (0..C * H * W).map(|e| y[e] + y[C * H * W + e]).collect();
    let shared = calibrated(&y, &mask, (&mean, [1, C, H, W]), 1e-10).unwrap();
    for f in 0..2 {
        let (m, at) = (&mask[f * H * W..][..H * W], f * C * H * W);
        let (got, want) = (inside(m, &shared[at..][..C * H * W]), inside(m, &truth));
        let e = off(&got, &want);
        println!("frame {f}: {e:.2e}");
        assert!(e < 1e-4, "{e}");
    }
    // An own copy for each frame is the same calibration.
    let own = calibrated(&y, &mask, (&mean.repeat(2), [2, C, H, W]), 1e-10).unwrap();
    assert_eq!(own, shared);
    let text = run("grappa", (&y, &mask), &[], 2).unwrap_err().to_string();
    assert!(
        text.contains("smaller than the window") || text.contains("centre"),
        "{text}"
    );
}

/// The block of the data's own mask, given as an array, is the calibration `grappa` finds itself.
#[test]
fn a_masks_own_block_as_an_array_changes_nothing() {
    let (y, mask) = (predictable(7), lines(2, 12));
    let own = run("grappa", (&y, &mask), &[], 2).unwrap().0;
    let from = W / 2 - 6;
    // Column 22 is sampled by the lattice and beside the block.
    let width = 13;
    let block: Vec<C32> = (0..C * H * width)
        .map(|e| y[e / width * W + from + e % width])
        .collect();
    let given = calibrated(&y, &mask, (&block, [1, C, H, width]), 0.01).unwrap();
    assert_eq!(own, given);
}

#[test]
fn a_calibration_of_other_coils_or_below_the_window_is_refused() {
    let (y, mask) = (predictable(7), lines(2, 12));
    for (dims, what) in [
        ([1, 3, H, W], "3 coils"),
        ([1, C, 4, W], "smaller than the window"),
    ] {
        let v = vec![C32::new(1.0, 0.0); dims.iter().product()];
        let text = calibrated(&y, &mask, (&v, dims), 0.01)
            .unwrap_err()
            .to_string();
        assert!(text.contains(what), "{text}");
    }
}
