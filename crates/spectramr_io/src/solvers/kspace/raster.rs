//! Line masks: the lines of each frame, the axes they lie along and the lattice they follow.

use crate::core::error::{Error, Result};
use crate::solvers::measure::{Lines, lines, profiles};
use std::ops::Range;

/// The lines of the `(frames, h, w)` planes of one mask.
#[derive(Clone, Debug)]
pub struct Raster {
    /// Lines, and samples along each.
    pub lines: usize,
    pub along: usize,
    /// Flat steps in a plane to the next line and to the next sample of a line.
    pub line_step: usize,
    pub along_step: usize,
    /// `(frames, lines)`.
    pub on: Vec<bool>,
}

impl Raster {
    pub fn new(mask: &[f32], (h, w): (usize, usize)) -> Option<Self> {
        let across = lines(mask, (h, w))?;
        let (profile, n) = profiles(mask, (h, w), across);
        let (along, line_step, along_step) = match across {
            Lines::AlongW => (h, 1, w),
            Lines::AlongH => (w, w, 1),
        };
        Some(Raster {
            lines: n,
            along,
            line_step,
            along_step,
            on: profile.iter().map(|v| *v != 0.0).collect(),
        })
    }

    /// [`Raster::new`], or an error naming `method`.
    pub fn of(method: &str, mask: &[f32], plane: (usize, usize)) -> Result<Self> {
        Self::new(mask, plane)
            .ok_or_else(|| Error::Value(format!("{method}: the mask is not one of whole lines")))
    }

    pub fn frames(&self) -> usize {
        self.on.len() / self.lines
    }

    pub fn frame(&self, f: usize) -> &[bool] {
        &self.on[f * self.lines..(f + 1) * self.lines]
    }

    /// The flat index in a plane of sample `s` of line `l`.
    pub fn at(&self, l: usize, s: usize) -> usize {
        l * self.line_step + s * self.along_step
    }

    /// The offset in the plane `(rows, columns)` of `l` lines.
    pub fn lag(&self, l: isize) -> (isize, isize) {
        if self.line_step == 1 { (0, l) } else { (l, 0) }
    }

    /// The run of lines about the centre that every frame samples.
    pub fn band(&self) -> Range<usize> {
        let every = |l: &usize| (0..self.frames()).all(|f| self.frame(f)[*l]);
        let c = self.lines / 2;
        let below = (0..c).rev().take_while(every).count();
        let above = (c..self.lines).take_while(every).count();
        if above == 0 {
            c..c
        } else {
            c - below..c + above
        }
    }
}

/// The `(r, q)` of the lattice `l % r == q` that `on` follows outside `band`, the smallest `r`.
pub fn lattice(on: &[bool], band: &Range<usize>) -> Option<(usize, usize)> {
    let outside = |l: &usize| !band.contains(l);
    let first = (0..on.len()).filter(outside).find(|&l| on[l]);
    let Some(first) = first else {
        return ((0..on.len()).filter(outside).count() == 0).then_some((1, 0));
    };
    (1..=on.len())
        .find(|r| {
            (0..on.len())
                .filter(outside)
                .all(|l| on[l] == (l % r == first % r))
        })
        .map(|r| (r, first % r))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_lattice_is_found_beside_its_band_and_not_without_one() {
        let on = |f: &dyn Fn(usize) -> bool| (0..24).map(f).collect::<Vec<bool>>();
        let third = on(&|l| l % 3 == 2 || (9..15).contains(&l));
        assert_eq!(lattice(&third, &(8..15)), Some((3, 2)));
        assert_eq!(lattice(&on(&|_| true), &(0..24)), Some((1, 0)));
        let broken = on(&|l| l % 3 == 2 && l != 20);
        assert!(lattice(&broken, &(12..12)).is_none_or(|v| v.0 > 3));
    }

    #[test]
    fn rows_and_columns_keep_their_steps() {
        let (h, w) = (6, 8);
        let columns: Vec<f32> = (0..h * w)
            .map(|e| f32::from(u8::from(e % w % 2 == 0)))
            .collect();
        let r = Raster::new(&columns, (h, w)).unwrap();
        assert_eq!((r.lines, r.along, r.at(3, 2), r.band()), (8, 6, 19, 4..5));
        assert_eq!(r.lag(2), (0, 2));
        let rows: Vec<f32> = (0..h * w)
            .map(|e| f32::from(u8::from(e / w % 2 == 0)))
            .collect();
        let r = Raster::new(&rows, (h, w)).unwrap();
        assert_eq!((r.lines, r.at(3, 2), r.lag(2)), (6, 26, (2, 0)));
    }
}
