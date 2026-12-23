//! What a `(h, w)` sampling mask says to a calibrated k-space method: the calibration block, the
//! local sampling patterns of a window and the window an `R`-fold pattern needs. Host arithmetic on
//! the mask alone, never on data.

use std::collections::{HashMap, VecDeque};
use std::sync::{Arc, Mutex};

use crate::core::error::{Error, Result};

/// A fully sampled block `(top, left, height, width)`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Block {
    pub top: usize,
    pub left: usize,
    pub height: usize,
    pub width: usize,
}

impl Block {
    fn holds(&self, i: usize, j: usize) -> bool {
        (self.top..self.top + self.height).contains(&i)
            && (self.left..self.left + self.width).contains(&j)
    }

    /// Positions of a `(wh, ww)` window inside the block.
    pub fn windows(&self, (wh, ww): (usize, usize)) -> usize {
        (self.height + 1).saturating_sub(wh) * (self.width + 1).saturating_sub(ww)
    }
}

/// The fully sampled rectangle holding the k-space centre `(h/2, w/2)` with the most positions of
/// `window`, of those the largest; empty when the centre is not sampled. On a line mask this is the
/// run of full lines through the centre.
pub fn calibration_block(mask: &[f32], (h, w): (usize, usize), window: (usize, usize)) -> Block {
    let (ci, cj) = (h / 2, w / 2);
    let on = |i: usize, j: usize| mask[i * w + j] != 0.0;
    // The sampled columns `[from, to)` of each row around the centre column.
    let runs: Vec<(usize, usize)> = (0..h)
        .map(|i| {
            if !on(i, cj) {
                return (cj, cj);
            }
            let from = (0..cj).rev().take_while(|&j| on(i, j)).count();
            let to = (cj + 1..w).take_while(|&j| on(i, j)).count();
            (cj - from, cj + 1 + to)
        })
        .collect();
    let mut best = Block::default();
    let mut worth = (0, 0);
    let (mut a, mut b) = (0, w);
    for top in (0..=ci).rev() {
        (a, b) = (a.max(runs[top].0), b.min(runs[top].1));
        let (mut left, mut right) = (a, b);
        for (bottom, run) in runs.iter().enumerate().skip(ci) {
            (left, right) = (left.max(run.0), right.min(run.1));
            if right <= left {
                break;
            }
            let (height, width) = (bottom - top + 1, right - left);
            let found = Block {
                top,
                left,
                height,
                width,
            };
            let value = (found.windows(window), height * width);
            if value > worth {
                (best, worth) = (found, value);
            }
        }
    }
    best
}

/// The window an axis needs, `2 R + 1` with `R` the modal spacing of the samples along it outside
/// the block, and 5 where the axis is fully sampled.
pub fn auto_window(mask: &[f32], (h, w): (usize, usize), block: Block) -> (usize, usize) {
    let axis = |lines: usize, len: usize, at: &dyn Fn(usize, usize) -> (usize, usize)| {
        let mut gaps = vec![0usize; len + 1];
        for line in 0..lines {
            let mut last: Option<usize> = None;
            for p in 0..len {
                let (i, j) = at(line, p);
                if mask[i * w + j] == 0.0 {
                    continue;
                }
                if let Some(q) = last {
                    let (a, b) = at(line, q);
                    if !(block.holds(i, j) && block.holds(a, b)) {
                        gaps[p - q] += 1;
                    }
                }
                last = Some(p);
            }
        }
        // The smallest of the most frequent spacings.
        let r = (1..=len).rev().max_by_key(|&g| gaps[g]).unwrap_or(1);
        if gaps[r] > 0 && r > 1 { 2 * r + 1 } else { 5 }
    };
    (axis(w, h, &|j, i| (i, j)), axis(h, w, &|i, j| (i, j)))
}

/// One local sampling geometry and the unsampled points that have it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Pattern {
    /// The sampled taps of the window, row-major indices into it, ascending.
    pub taps: Vec<usize>,
    /// Flat indices of the points.
    pub points: Vec<usize>,
}

/// The unsampled points grouped by the sampling of the `(wh, ww)` window centred on each, in the
/// order of each pattern's first point. Beyond the grid counts as unsampled.
pub fn patterns(mask: &[f32], (h, w): (usize, usize), (wh, ww): (usize, usize)) -> Vec<Pattern> {
    let mut at: HashMap<Vec<usize>, usize> = HashMap::new();
    let mut out: Vec<Pattern> = Vec::new();
    let mut taps = Vec::with_capacity(wh * ww);
    for p in (0..h * w).filter(|&p| mask[p] == 0.0) {
        let (i, j) = (p / w, p % w);
        taps.clear();
        for t in 0..wh * ww {
            let (y, x) = (i + t / ww, j + t % ww);
            let inside = y >= wh / 2 && x >= ww / 2 && y - wh / 2 < h && x - ww / 2 < w;
            if inside && mask[(y - wh / 2) * w + x - ww / 2] != 0.0 {
                taps.push(t);
            }
        }
        let k = *at.entry(taps.clone()).or_insert_with(|| {
            out.push(Pattern {
                taps: taps.clone(),
                points: Vec::new(),
            });
            out.len() - 1
        });
        out[k].points.push(p);
    }
    out
}

/// The longest period a lattice is looked for with.
const PERIODS: usize = 16;

/// How far `mask` is from a regular lattice outside `block`: the share of sample pairs one period
/// apart that differ, at the best period, the worse of the two axes. Only the acquired rectangle
/// counts, so unacquired borders do not. 0 for a lattice.
pub fn off_lattice(mask: &[f32], (h, w): (usize, usize), block: Block) -> f64 {
    let on = |i: usize, j: usize| mask[i * w + j] != 0.0;
    let extent = |n: usize, any: &dyn Fn(usize) -> bool| {
        let first = (0..n).find(|&k| any(k)).unwrap_or(0);
        first..(0..n).rfind(|&k| any(k)).map_or(0, |k| k + 1)
    };
    let rows = extent(h, &|i| (0..w).any(|j| on(i, j)));
    let columns = extent(w, &|j| (0..h).any(|i| on(i, j)));
    let axis = |(di, dj): (usize, usize)| {
        let share = |period: usize| {
            let (mut pairs, mut differ) = (0usize, 0usize);
            for i in rows.clone() {
                for j in columns.clone() {
                    let (a, b) = (i + di * period, j + dj * period);
                    if rows.contains(&a)
                        && columns.contains(&b)
                        && !block.holds(i, j)
                        && !block.holds(a, b)
                    {
                        pairs += 1;
                        differ += usize::from(on(i, j) != on(a, b));
                    }
                }
            }
            (pairs > 0).then(|| differ as f64 / pairs as f64)
        };
        let found = (1..=PERIODS).filter_map(share);
        found.fold(f64::NAN, f64::min)
    };
    axis((1, 0)).max(axis((0, 1)))
}

/// What one mask says for one window choice.
#[derive(Debug)]
pub struct Geometry {
    pub window: (usize, usize),
    pub block: Block,
    pub patterns: Vec<Pattern>,
}

type Key = (Vec<u64>, (usize, usize), (Option<usize>, Option<usize>));

/// Masks whose geometry is kept: the quality checks and the solve read the same ones.
const KEPT: usize = 64;
static SEEN: Mutex<VecDeque<(Key, Arc<Geometry>)>> = Mutex::new(VecDeque::new());

/// The window (`given` or automatic), block and patterns of one `(h, w)` mask. The block is chosen
/// for a 5 x 5 window to find the spacing, then for the window itself.
pub fn geometry(
    mask: &[f32],
    plane: (usize, usize),
    given: (Option<usize>, Option<usize>),
) -> Arc<Geometry> {
    let mut bits = vec![0u64; mask.len().div_ceil(64)];
    for (i, _) in mask.iter().enumerate().filter(|v| *v.1 != 0.0) {
        bits[i / 64] |= 1 << (i % 64);
    }
    let key: Key = (bits, plane, given);
    let lock = || SEEN.lock().unwrap_or_else(|e| e.into_inner());
    if let Some((_, g)) = lock().iter().find(|(k, _)| *k == key) {
        return g.clone();
    }
    let auto = fitted(mask, plane);
    let window = (given.0.unwrap_or(auto.0), given.1.unwrap_or(auto.1));
    let found = Arc::new(Geometry {
        window,
        block: calibration_block(mask, plane, window),
        patterns: patterns(mask, plane, window),
    });
    let mut seen = lock();
    seen.truncate(KEPT - 1);
    seen.push_front((key, found.clone()));
    found
}

/// The window the mask asks for, from the block of a 5 x 5 one.
fn fitted(mask: &[f32], plane: (usize, usize)) -> (usize, usize) {
    auto_window(mask, plane, calibration_block(mask, plane, (5, 5)))
}

/// The calibration block of [`geometry`] with no window given, without its patterns.
pub fn block_of(mask: &[f32], plane: (usize, usize)) -> Block {
    calibration_block(mask, plane, fitted(mask, plane))
}

/// An error when `mask` leaves the k-space centre unsampled.
pub fn centre(method: &str, mask: &[f32], (h, w): (usize, usize)) -> Result<()> {
    if mask[h / 2 * w + w / 2] != 0.0 {
        return Ok(());
    }
    Err(Error::Value(format!(
        "{method}: the mask does not sample the k-space centre ({}, {}), so there is no \
         calibration block",
        h / 2,
        w / 2
    )))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn columns(h: usize, w: usize, on: impl Fn(usize) -> bool) -> Vec<f32> {
        (0..h * w).map(|e| f32::from(u8::from(on(e % w)))).collect()
    }

    /// Every second column and columns 6..10: the block is the run 6..=10 over every row.
    #[test]
    fn a_line_mask_has_its_centre_run_as_block_and_two_r_plus_one_as_window() {
        let m = columns(8, 16, |j| j % 2 == 0 || (6..10).contains(&j));
        let b = calibration_block(&m, (8, 16), (5, 5));
        assert_eq!((b.top, b.left, b.height, b.width), (0, 6, 8, 5));
        assert_eq!(b.windows((5, 5)), 4);
        assert_eq!(auto_window(&m, (8, 16), b), (5, 5));
        let third = columns(8, 18, |j| j % 3 == 0 || (8..11).contains(&j));
        let b = calibration_block(&third, (8, 18), (5, 5));
        assert_eq!(auto_window(&third, (8, 18), b), (5, 7));
        assert_eq!(
            calibration_block(&[0.0; 16], (4, 4), (1, 1)).windows((1, 1)),
            0
        );
    }

    /// A 2 x 2 lattice with a 6 x 6 centre: the block is the centre square, not a lattice row.
    #[test]
    fn a_lattice_has_the_sampled_square_as_block() {
        let n = 16;
        let m: Vec<f32> = (0..n * n)
            .map(|e| {
                let (i, j) = (e / n, e % n);
                let centre = (5..11).contains(&i) && (5..11).contains(&j);
                f32::from(u8::from(centre || (i % 2 == 0 && j % 2 == 0)))
            })
            .collect();
        let b = calibration_block(&m, (n, n), (5, 5));
        assert!(b.height >= 6 && b.width >= 6, "{b:?}");
        assert_eq!(auto_window(&m, (n, n), b), (5, 5));
    }

    /// Lines and a CAIPI lattice are regular, with or without a centre block; random lines are not.
    #[test]
    fn only_a_regular_lattice_has_nothing_off_it() {
        let (h, w) = (32, 48);
        let share = |m: &[f32]| off_lattice(m, (h, w), calibration_block(m, (h, w), (5, 5)));
        let thirds = columns(h, w, |j| j % 3 == 1 || (18..30).contains(&j));
        assert_eq!(share(&thirds), 0.0);
        let banded = columns(h, w, |j| {
            (8..40).contains(&j) && (j % 2 == 0 || (20..28).contains(&j))
        });
        assert_eq!(share(&banded), 0.0);
        let caipi: Vec<f32> = (0..h * w)
            .map(|e| {
                let (i, j) = (e / w, e % w);
                f32::from(u8::from(
                    (i % 4 == 0 && j % 2 == 0) || (i % 4 == 2 && j % 2 == 1),
                ))
            })
            .collect();
        assert_eq!(share(&caipi), 0.0);
        let uneven = [0, 2, 7, 9, 12, 17, 33, 36, 41, 46];
        let random = columns(h, w, |j| uneven.contains(&j) || (18..30).contains(&j));
        assert!(share(&random) > 0.05, "{}", share(&random));
    }

    /// Every unsampled point is in one pattern, whose taps are the sampled neighbours.
    #[test]
    fn patterns_partition_the_unsampled_points() {
        let m = columns(4, 6, |j| j % 2 == 0);
        let found = patterns(&m, (4, 6), (3, 3));
        let mut all: Vec<usize> = found.iter().flat_map(|p| p.points.clone()).collect();
        all.sort_unstable();
        assert_eq!(all, (0..24).filter(|e| e % 2 == 1).collect::<Vec<_>>());
        // Point (0, 1): the row above is off the grid; columns 0 and 2 are sampled.
        let first = &found[0];
        assert_eq!((first.points[0], &first.taps[..]), (1, &[3, 5, 6, 8][..]));
        // Point (0, 5), the last column, sees column 4 only.
        let edge = found.iter().find(|p| p.points.contains(&5)).unwrap();
        assert_eq!(edge.taps, vec![3, 6]);
    }
}
