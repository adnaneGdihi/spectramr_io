//! `grappa` on separate calibration data (TGRAPPA).

use super::fitting::unsampled;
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

/// Zeros between samples are unmeasured positions; zeros around them, in one coil, or here and there
/// are not.
#[test]
fn a_calibration_with_unsampled_positions_is_told_from_a_complete_one() {
    let (full, window) = (predictable(7), (5, 5));
    let keep = |on: &dyn Fn(usize, usize, usize) -> bool| -> Vec<C32> {
        let at = |e: usize| (e / (H * W), e % (H * W) / W, e % W);
        (full.iter().enumerate())
            .map(|(e, v)| match on(at(e).0, at(e).1, at(e).2) {
                true => *v,
                false => C32::default(),
            })
            .collect()
    };
    let judge = |v: &[C32]| unsampled(v, (H, W), window);
    let oval = |i: usize, j: usize| {
        let (y, x) = (i as f64 / 12.0 - 1.0, j as f64 / 16.0 - 1.0);
        y * y + x * x <= 1.0
    };
    let complete: [(&str, Vec<C32>); 6] = [
        ("full", full.clone()),
        ("a silent coil", keep(&|c, _, _| c != 1)),
        (
            "padded",
            keep(&|_, i, j| (4..H - 3).contains(&i) && j < W - 9),
        ),
        ("an elliptical shutter", keep(&|_, i, j| oval(i, j))),
        (
            "a few exact zeros",
            keep(&|_, i, j| (i, j) != (9, 9) && (i, j) != (9, 20)),
        ),
        ("no signal", keep(&|_, _, _| false)),
    ];
    for (what, v) in &complete {
        assert_eq!(judge(v), None, "{what}");
    }
    let partial: [(&str, Vec<C32>, &str); 7] = [
        (
            "every third column",
            keep(&|_, _, j| j % 3 == 0),
            "column 1 is zero",
        ),
        (
            "one column missing",
            keep(&|_, _, j| j != 20),
            "column 20 is zero",
        ),
        ("one row missing", keep(&|_, i, _| i != 7), "row 7 is zero"),
        (
            "every second point",
            keep(&|_, i, j| (i + j) % 2 == 0),
            "of 24 samples",
        ),
        (
            "points at random",
            keep(&|_, i, j| draw_at(i * W + j)),
            "samples",
        ),
        (
            "one column",
            keep(&|_, _, j| j == 3),
            "24 x 1, less than the window",
        ),
        (
            "a padded lattice",
            keep(&|_, i, j| i > 3 && j > 5 && j % 2 == 0),
            "column 7 is zero",
        ),
    ];
    for (what, v, says) in &partial {
        let why = judge(v).unwrap_or_default();
        assert!(why.contains(says), "{what}: {why}");
    }
}

/// Half of the positions.
fn draw_at(e: usize) -> bool {
    crate::solvers::tests::draw(4, H * W)[e].re > 0.0
}

/// One frame's zero-filled lines, in the shared form and as the second of two items.
#[test]
fn a_zero_filled_frame_is_refused_as_the_calibration() {
    let (y, mask) = (predictable(7).repeat(2), interleaved());
    let frame: Vec<C32> = (0..C * H * W).map(|e| y[e] * mask[e % (H * W)]).collect();
    let good = &y[..C * H * W];
    for (v, lead, item) in [(frame.clone(), 1, 0), ([good, &frame].concat(), 2, 1)] {
        let text = calibrated(&y, &mask, (&v, [lead, C, H, W]), 0.01)
            .unwrap_err()
            .to_string();
        let want = format!("calibration {item} is not fully sampled: column 1");
        assert!(text.contains(&want), "{text}");
    }
}
