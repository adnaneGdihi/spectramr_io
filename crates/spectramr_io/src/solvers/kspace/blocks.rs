//! The calibration of every mask's fully sampled block, and the refusal of one too small.

use super::super::space::Coils;
use super::calib::Calib;
use super::geometry::{Block, block_about, centre as sampled_centre};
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

/// The fully sampled rectangle of the mask with the most positions of `window`, of those the
/// largest, wherever it lies: no block about any sample holds more.
pub fn largest_block(mask: &[f32], (h, w): (usize, usize), window: (usize, usize)) -> Block {
    let mut best = Block::default();
    let mut worth = (0, 0);
    // The sampled run of every column that ends at the row, and a stack of rising runs.
    let mut up = vec![0usize; w + 1];
    let mut open: Vec<(usize, usize)> = Vec::with_capacity(w + 1);
    for i in 0..h {
        for j in 0..w {
            up[j] = if mask[i * w + j] != 0.0 { up[j] + 1 } else { 0 };
        }
        open.clear();
        for (j, &height) in up.iter().enumerate() {
            let mut left = j;
            while let Some(&(from, tall)) = open.last().filter(|b| b.1 >= height) {
                open.pop();
                left = from;
                if tall == 0 {
                    continue;
                }
                let found = Block {
                    top: i + 1 - tall,
                    left: from,
                    height: tall,
                    width: j - from,
                };
                let value = (found.windows(window), found.height * found.width);
                if value > worth {
                    (best, worth) = (found, value);
                }
            }
            open.push((left, height));
        }
    }
    best
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::solvers::kspace::geometry::{block_about, calibration_block};

    /// A small centre square and a large one aside: no block about any sample holds more.
    #[test]
    fn the_largest_block_bounds_the_block_about_every_sample() {
        let (h, w) = (20, 24);
        let m: Vec<f32> = (0..h * w)
            .map(|e| {
                let (i, j) = (e / w, e % w);
                let centre = (8..13).contains(&i) && (10..15).contains(&j);
                let aside = (2..15).contains(&i) && (15..23).contains(&j);
                f32::from(u8::from(centre || aside || (i + j) % 3 == 0))
            })
            .collect();
        let big = largest_block(&m, (h, w), (5, 5));
        assert!(big.windows((5, 5)) > calibration_block(&m, (h, w), (5, 5)).windows((5, 5)));
        let mut most = 0;
        for e in (0..h * w).filter(|&e| m[e] != 0.0) {
            let b = block_about(&m, (h, w), (5, 5), (e / w, e % w));
            most = most.max(b.windows((5, 5)));
        }
        assert_eq!(big.windows((5, 5)), most);
    }
}
