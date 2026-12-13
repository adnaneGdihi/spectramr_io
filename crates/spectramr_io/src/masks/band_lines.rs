//! The line masks of the Cartesian degradations: a centred band plus outer lines, over the
//! `h` lines of one axis (`degrade::undersample`, `cs_recon_artifacts`). The band is
//! [`acs_lines`](super::rules::acs_lines); the outer lines come from the caller's order.

use super::rules::{AcsRule, acs_lines};
use std::ops::Range;

/// The lines outside `band`, ascending: the pool the outer lines are drawn from.
pub fn outside(h: usize, band: &Range<usize>) -> Vec<usize> {
    (0..band.start).chain(band.end..h).collect()
}

/// Sets the band and the `outer` lines of `lines` to `on`.
pub fn mark<T: Copy>(lines: &mut [T], band: Range<usize>, outer: &[usize], on: T) {
    lines[band].fill(on);
    outer.iter().for_each(|&l| lines[l] = on);
}

/// `h` entries, `on` for the band and the `outer` lines, `off` elsewhere.
pub fn with_band<T: Copy>(h: usize, band: Range<usize>, outer: &[usize], on: T, off: T) -> Vec<T> {
    let mut lines = vec![off; h];
    mark(&mut lines, band, outer, on);
    lines
}

/// `outer_line_count`: the lines beyond a `centre`-line band that reach `target` kept lines.
pub fn outer_count(centre: usize, target: i64) -> usize {
    (centre as i64).max(target).saturating_sub(centre as i64) as usize
}

/// The band and outer count of `cartesian_undersamp` at `target = round(h / R)` kept lines.
pub fn capped_budget(h: usize, cf: f64, target: i64) -> (Range<usize>, usize) {
    let band = acs_lines(h, cf, AcsRule::TruncCappedOnDc { cap: target });
    let n = outer_count(band.len(), target);
    (band, n)
}
