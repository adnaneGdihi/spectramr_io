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
