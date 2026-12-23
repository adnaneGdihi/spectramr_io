//! The calibration of every mask's fully sampled block, and the refusal of one too small.

use super::super::space::Coils;
use super::calib::Calib;
use super::geometry::{Block, block_about, centre as sampled_centre};
use super::lattice::largest_block;
use crate::core::error::{Error, Result};

/// The calibration of every mask's block, refused where its windows number under `need`.
pub(super) fn calibrations(
    name: &str,
    coils: Coils,
    (geometry, masks): (&[f32], usize),
    window: (usize, usize),
    need: impl Fn(&Calib) -> usize,
) -> Result<Vec<Calib>> {
    let plane = (coils.grid.h, coils.grid.w);
    let at = (plane.0 / 2, plane.1 / 2);
    let each = geometry.chunks(plane.0 * plane.1).take(masks);
    each.map(|mask| {
        if mask[at.0 * plane.1 + at.1] == 0.0 {
            sampled_centre(name, mask, plane)?;
        }
        let block = block_about(mask, plane, window, at);
        let what = "the fully sampled centre block is";
        checked(coils, block, window, need(&of(coils, block, window)))
            .map_err(|short| Error::Value(format!("{name}: {what} {short}")))
    })
    .collect()
}

/// [`calibrations`] where `symmetric` holds the samples of each `mask` whose mirror about the
/// item's sample of `centres` is sampled too: the block around that sample.
pub(super) fn mirrored_calibrations(
    name: &str,
    coils: Coils,
    (symmetric, masks): (&[f32], &[f32]),
    centres: &[(usize, usize)],
    window: (usize, usize),
    need: impl Fn(&Calib) -> usize,
) -> Result<Vec<Calib>> {
    let plane = (coils.grid.h, coils.grid.w);
    let n = plane.0 * plane.1;
    let each = symmetric
        .chunks(n)
        .zip(masks.chunks(n).cycle())
        .zip(centres);
    each.map(|((both, mask), &(ci, cj))| {
        // Only a blank item has its centre unsampled.
        if both[ci * plane.1 + cj] == 0.0 {
            sampled_centre(name, both, plane)?;
        }
        let block = block_about(both, plane, window, (ci, cj));
        checked(coils, block, window, need(&of(coils, block, window))).map_err(|short| {
            let own = block_about(mask, plane, window, (ci, cj));
            Error::Value(format!(
                "{name}: where the mask and its mirror about sample ({ci}, {cj}) both sample, the \
                 block that calibrates is {short}. The mask's own fully sampled block around that \
                 sample is {} x {}",
                own.height, own.width
            ))
        })
    })
    .collect()
}

/// The largest block of every mask, which no block of [`mirrored_calibrations`] exceeds: what a
/// device's measuring pass, which has no centres, sizes its scratch by.
pub(super) fn largest_calibrations(
    name: &str,
    coils: Coils,
    masks: &[f32],
    window: (usize, usize),
    need: impl Fn(&Calib) -> usize,
) -> Result<Vec<Calib>> {
    let plane = (coils.grid.h, coils.grid.w);
    let each = masks.chunks(plane.0 * plane.1);
    each.map(|mask| {
        let block = largest_block(mask, plane, window);
        checked(coils, block, window, need(&of(coils, block, window))).map_err(|short| {
            Error::Value(format!(
                "{name}: the largest fully sampled block of the mask is {short}"
            ))
        })
    })
    .collect()
}

fn of(coils: Coils, block: Block, window: (usize, usize)) -> Calib {
    Calib {
        coils: coils.coils,
        plane: (coils.grid.h, coils.grid.w),
        window,
        block,
    }
}

/// The calibration of `block`, or what it lacks.
fn checked(
    coils: Coils,
    block: Block,
    window: (usize, usize),
    need: usize,
) -> std::result::Result<Calib, String> {
    let calib = of(coils, block, window);
    if block.height < window.0 || block.width < window.1 || calib.equations() < need {
        return Err(format!(
            "{} x {} and holds {} windows of {} x {}; {need} unknowns need as many",
            block.height,
            block.width,
            calib.equations(),
            window.0,
            window.1
        ));
    }
    Ok(calib)
}
