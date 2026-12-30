//! Blood followed from cell to cell through the flow of a net of vessels, in closed form in each cell
//! (Pollock, Ground Water 26:743, 1988): `python/spectramr_io/flow_trace.py` states the method.
//! `backend/cuda/streamline.cu` is its twin.

use crate::core::error::{Error, Result};
use crate::core::scoped_par;

/// In place of a cell's neighbour: a wall, and a cell where the streamlines are done.
pub const WALL: i64 = -1;
pub const OUT: i64 = -2;
/// Below this a rate is no flow, and a relative change of the velocity takes its series.
const REST: f64 = 1e-12;
const FLAT: f64 = 1e-6;

/// The flow: per cell, axis and side (low, high) the velocity through the face over the length of the
/// cell, and the cell behind it, [`WALL`] or [`OUT`].
#[derive(Clone, Copy)]
pub struct Faces<'a> {
    pub rate: &'a [f64],
    pub next: &'a [i64],
    /// The most cells a streamline crosses.
    pub most: usize,
}

impl Faces<'_> {
    pub fn cells(&self) -> usize {
        self.next.len() / 6
    }

    pub fn check(&self, cell: &[i64], place: &[f64]) -> Result<()> {
        let bad = |what: &str| Err(Error::Value(format!("streamlines: {what}")));
        let n = self.cells() as i64;
        if self.next.len() != 6 * self.cells() || self.rate.len() != self.next.len() {
            return bad("a cell needs six rates and six neighbours");
        }
        if place.len() != 3 * cell.len() {
            return bad("a start needs a cell and three places");
        }
        if !cell.iter().all(|c| (0..n).contains(c))
            || !self.next.iter().all(|c| (OUT..n).contains(c))
        {
            return bad("a cell is not one of the flow");
        }
        Ok(())
    }

    /// How long the streamline from `place` (0 to 1 across each axis) in `cell` takes to come to a face
    /// marked [`OUT`]; infinite where it ends or comes to rest before.
    fn way(&self, mut cell: usize, mut place: [f64; 3]) -> f64 {
        let mut passed = 0.0;
        for _ in 0..self.most {
            let faces = &self.rate[6 * cell..][..6];
            let (mut first, mut axis) = (f64::INFINITY, 0);
            let mut here = [0.0; 3];
            let mut slope = [0.0; 3];
            for a in 0..3 {
                let (low, high) = (faces[2 * a], faces[2 * a + 1]);
                slope[a] = high - low;
                here[a] = low + slope[a] * place[a];
                let (goal, edge) = if here[a] > 0.0 {
                    (high, 1.0)
                } else {
                    (low, 0.0)
                };
                if !(goal * here[a] > 0.0 && here[a].abs() > REST) {
                    continue;
                }
                let ratio = slope[a] * (edge - place[a]) / here[a];
                let time = match ratio.abs() < FLAT {
                    true => (edge - place[a]) / here[a] * (1.0 - ratio / 2.0),
                    false => libm::log1p(ratio.max(-1.0 + 1e-15)) / slope[a],
                };
                if time < first {
                    (first, axis) = (time, a);
                }
            }
            if first.is_infinite() {
                return first;
            }
            let side = usize::from(here[axis] > 0.0);
            passed += first;
            match self.next[6 * cell + 2 * axis + side] {
                OUT => return passed,
                on if on < 0 => return f64::INFINITY,
                on => cell = on as usize,
            }
            for a in 0..3 {
                let grown = slope[a] * first;
                let moved = match grown.abs() < FLAT {
                    true => here[a] * first * (1.0 + grown / 2.0),
                    false => here[a] * libm::expm1(grown) / slope[a],
                };
                place[a] = (place[a] + moved).clamp(0.0, 1.0);
            }
            place[axis] = 1.0 - side as f64;
        }
        f64::INFINITY
    }
}

/// The way of the streamline from every `cell`, at `place` `(3, start)`.
pub fn follow(f: &Faces, cell: &[i64], place: &[f64], threads: usize) -> Result<Vec<f64>> {
    f.check(cell, place)?;
    let (mut out, m) = (vec![0.0; cell.len()], cell.len());
    scoped_par::try_for_each_run(&mut out, 1, threads, |first, run| {
        for (i, v) in (first..).zip(run) {
            *v = f.way(cell[i] as usize, [place[i], place[m + i], place[2 * m + i]]);
        }
        Ok::<_, Error>(())
    })?;
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Cells in a row along x, the last one `last`, with rate `r(i)` through face i.
    fn row(n: usize, last: i64, r: impl Fn(usize) -> f64) -> (Vec<f64>, Vec<i64>) {
        let rate = (0..n).flat_map(|i| [r(i), r(i + 1), 0.0, 0.0, 0.0, 0.0]);
        let on = |i: usize| if i + 1 == n { last } else { i as i64 + 1 };
        let next = (0..n).flat_map(|i| [i as i64 - 1, on(i), WALL, WALL, WALL, WALL]);
        (rate.collect(), next.collect())
    }

    fn ways(rate: &[f64], next: &[i64], most: usize, threads: usize) -> Vec<f64> {
        let n = next.len() / 6;
        let cell: Vec<i64> = (0..n as i64).collect();
        follow(
            &Faces { rate, next, most },
            &cell,
            &vec![0.5; 3 * n],
            threads,
        )
        .unwrap()
    }

    #[test]
    fn an_even_flow_takes_a_cell_after_the_other() {
        let (rate, next) = row(9, OUT, |_| 2.0);
        for threads in [1, 4] {
            for (i, v) in ways(&rate, &next, 99, threads).iter().enumerate() {
                assert!((v - (8.5 - i as f64) / 2.0).abs() < 1e-14, "{i} {v}");
            }
        }
    }

    #[test]
    fn a_flow_that_speeds_up_takes_the_logarithm() {
        // dx/dt = 1 + x from 0.5 to 6.
        let (rate, next) = row(6, OUT, |i| 1.0 + i as f64);
        let got = ways(&rate, &next, 99, 1)[0];
        assert!((got - (7.0f64 / 1.5).ln()).abs() < 1e-14, "{got}");
    }

    #[test]
    fn what_ends_rests_or_turns_for_ever_is_never_out() {
        let (rate, next) = row(5, WALL, |_| 1.0);
        assert!(ways(&rate, &next, 99, 1).iter().all(|v| v.is_infinite()));
        let (rate, next) = row(5, OUT, |i| if i == 5 { 0.0 } else { 1.0 });
        assert!(ways(&rate, &next, 99, 1).iter().all(|v| v.is_infinite()));
        let (rate, next) = row(5, OUT, |_| 1.0);
        let short = ways(&rate, &next, 3, 1);
        assert!(short[1].is_infinite() && short[2].is_finite());
    }

    #[test]
    fn a_cell_that_is_not_there_is_refused() {
        let (rate, mut next) = row(3, OUT, |_| 1.0);
        let f = |next: &[i64], cell: i64, place: &[f64]| {
            follow(
                &Faces {
                    rate: &rate,
                    next,
                    most: 9,
                },
                &[cell],
                place,
                1,
            )
            .is_err()
        };
        assert!(!f(&next, 0, &[0.5; 3]));
        assert!(f(&next, 3, &[0.5; 3]) && f(&next, -1, &[0.5; 3]) && f(&next, 0, &[0.5; 2]));
        next[1] = 3;
        assert!(f(&next, 0, &[0.5; 3]));
    }
}
