//! How far a mask is from a regular lattice outside its calibration block.

use super::geometry::Block;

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
