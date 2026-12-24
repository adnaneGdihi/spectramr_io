//! The lattice a mask follows outside its calibration block.

use super::geometry::{Block, Geometry, PERIODS};
use std::ops::Range;

/// Why the lattice kernels of a mask cannot be fitted.
pub(super) enum Unfit {
    /// The calibration block is smaller than the window.
    Block,
    /// The mask outside its block is no lattice.
    Lattice,
    /// Lines of the lattice are unacquired beyond the acquired rectangle.
    Border,
    /// A class of missing points has no sample in the window.
    Sources,
    /// Fewer equations than unknowns without a ridge.
    Ridge { equations: usize, unknowns: usize },
}

/// The lattice a mask follows outside its calibration block.
pub(super) struct Lattice {
    /// The share of the plane on the lattice: `1 / acceleration` where the periods divide it.
    pub fraction: f64,
}

/// The lattice of the mask whose block, window and unsampled points `g` holds.
pub(super) fn lattice_of(
    (h, w): (usize, usize),
    g: &Geometry,
) -> std::result::Result<Lattice, Unfit> {
    if g.patterns.is_empty() {
        return Ok(Lattice { fraction: 1.0 });
    }
    let mut mask = vec![1.0f32; h * w];
    g.patterns
        .iter()
        .flat_map(|p| &p.points)
        .for_each(|&q| mask[q] = 0.0);
    let (mask, (rows, cols)) = (&mask[..], acquired(&mask, (h, w)));
    let period = |d| {
        let zero = |p: &usize| differing(mask, w, g.block, (&rows, &cols), d, *p) == Some(0.0);
        (1..=PERIODS).find(zero).ok_or(Unfit::Lattice)
    };
    let (ph, pw) = (period((1, 0))?, period((0, 1))?);
    let residue = |i: usize, j: usize| (i % ph) * pw + j % pw;
    let mut on = vec![false; ph * pw];
    for i in rows.clone() {
        for j in cols.clone() {
            if mask[i * w + j] != 0.0 && !g.block.holds(i, j) {
                on[residue(i, j)] = true;
            }
        }
    }
    let shift = |a: usize, b: usize| residue(a / pw + b / pw, a % pw + b % pw);
    let first = on.iter().position(|&v| v).ok_or(Unfit::Lattice)?;
    // The sampled residues are a coset of a subgroup: their differences are closed under addition.
    let back = (ph - first / pw) % ph * pw + (pw - first % pw) % pw;
    let sampled: Vec<usize> = (0..ph * pw).filter(|&r| on[r]).collect();
    let group: Vec<usize> = sampled.iter().map(|&r| shift(r, back)).collect();
    let closed = |&a: &usize| group.iter().all(|&b| group.contains(&shift(a, b)));
    if !group.iter().all(closed) {
        return Err(Unfit::Lattice);
    }
    let (wh, ww) = g.window;
    let reached = |r: usize| {
        (0..wh * ww).any(|t| {
            let (i, j) = (
                r / pw + ph * wh + t / ww - wh / 2,
                r % pw + pw * ww + t % ww - ww / 2,
            );
            on[residue(i, j)]
        })
    };
    if !(0..ph * pw).all(reached) {
        return Err(Unfit::Sources);
    }
    let mut total = 0;
    for i in 0..h {
        for j in 0..w {
            if !on[residue(i, j)] {
                continue;
            }
            total += 1;
            if mask[i * w + j] == 0.0 {
                let inside = rows.contains(&i) && cols.contains(&j);
                return Err(if inside {
                    Unfit::Lattice
                } else {
                    Unfit::Border
                });
            }
        }
    }
    Ok(Lattice {
        fraction: total as f64 / (h * w) as f64,
    })
}

/// The rows and columns the acquisition reaches.
pub(super) fn acquired(mask: &[f32], (h, w): (usize, usize)) -> (Range<usize>, Range<usize>) {
    let on = |i: usize, j: usize| mask[i * w + j] != 0.0;
    let extent = |n: usize, any: &dyn Fn(usize) -> bool| {
        let first = (0..n).find(|&k| any(k)).unwrap_or(0);
        first..(0..n).rfind(|&k| any(k)).map_or(0, |k| k + 1)
    };
    let rows = extent(h, &|i| (0..w).any(|j| on(i, j)));
    (rows, extent(w, &|j| (0..h).any(|i| on(i, j))))
}

/// The share of the sample pairs `period` apart along `(di, dj)`, both outside `block`, that differ.
pub(super) fn differing(
    mask: &[f32],
    w: usize,
    block: Block,
    (rows, columns): (&Range<usize>, &Range<usize>),
    (di, dj): (usize, usize),
    period: usize,
) -> Option<f64> {
    let on = |i: usize, j: usize| mask[i * w + j] != 0.0;
    let (mut pairs, mut differ) = (0usize, 0usize);
    for i in rows.clone() {
        for j in columns.clone() {
            let (a, b) = (i + di * period, j + dj * period);
            if rows.contains(&a) && columns.contains(&b) && !block.holds(i, j) && !block.holds(a, b)
            {
                pairs += 1;
                differ += usize::from(on(i, j) != on(a, b));
            }
        }
    }
    (pairs > 0).then_some(differ as f64 / pairs as f64)
}
