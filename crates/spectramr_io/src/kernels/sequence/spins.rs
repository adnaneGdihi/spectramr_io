//! The rotations of RF pulses that their flip angle does not give, one per cell.

use super::{C32, C64};
use crate::core::error::{Error, Result};
use crate::pulseq::{Period, Program};

/// The spinors `(a, b)` of every kind of pulse in every cell, `(kind, 2, cell)`, and the kind of
/// every period. `U = [[a, -b*], [b, a*]]` holds what the pulse does beyond free precession up to its
/// centre and on from it, for a period of phase 0.
#[derive(Clone, Copy, Debug)]
pub struct Spins<'a> {
    pub of_period: &'a [usize],
    pub table: &'a [C32],
}

impl Spins<'_> {
    pub fn check(&self, p: &Program, cells: usize) -> Result<()> {
        let kinds = self.of_period.iter().map(|k| k + 1).max().unwrap_or(0);
        if self.of_period.len() != p.periods.len() || self.table.len() != 2 * cells * kinds {
            return Err(Error::Value(format!(
                "play: the rotations must be (2 * {kinds}, {cells}) for {} RF pulses",
                p.periods.len()
            )));
        }
        Ok(())
    }

    /// Turns the first `states` of `amp` `(state, slot, cell)` by the pulse of period `index`.
    pub(super) fn rotate(
        &self,
        index: usize,
        p: &Period,
        cell: &[usize],
        amp: &mut [C32],
        states: usize,
    ) {
        let n = cell.len();
        let cells = self.table.len() / (2 * self.of_period.iter().max().map_or(1, |k| k + 1));
        let (a, b) = self.table[2 * cells * self.of_period[index]..][..2 * cells].split_at(cells);
        let e = C64::from_polar(1.0, p.phase_rad);
        let e = C32::new(e.re as f32, e.im as f32);
        let turn: Vec<([C32; 4], f32)> = cell
            .iter()
            .map(|&i| {
                let (a, b) = (a[i], b[i] * e);
                let mixed = [a.conj() * a.conj(), b * b, a.conj() * b * 2.0, a * b];
                (mixed, a.norm_sqr() - b.norm_sqr())
            })
            .collect();
        for s in amp.chunks_mut(3 * n).take(states) {
            let (fa, rest) = s.split_at_mut(n);
            let (fb, fz) = rest.split_at_mut(n);
            for (((a, b), z), ([aa, bb, ab, c], d)) in fa.iter_mut().zip(fb).zip(fz).zip(&turn) {
                let (x, y, w) = (*a, *b, *z);
                *a = aa * x - bb * y.conj() + ab * w;
                *b = aa * y - bb * x.conj() + ab * w.conj();
                *z = w * d - c.conj() * x - c * y.conj();
            }
        }
    }
}
