//! The readouts as a sum over the cells for every sample, `sq_readout` and `sq_sum`: the definition
//! the matrix products of [`super::lines`] are tested against. No play takes it by itself.

use super::{BLOCK, Frame};
use crate::backend::cuda::runtime::common::{aligned, grid_checked, u};
use crate::backend::cuda::runtime::rt::Arg;
use crate::core::error::Result;
use crate::kernels::sequence::{Grid, Seen};
use crate::pulseq::{Program, Readout, Segment};
use std::f64::consts::FRAC_PI_2;

/// `COIL_GROUP` of `sequence.cu`.
const COIL_GROUP: usize = 8;
/// Bound on the row sums held at once, in complex128 values (64 MB).
const MAX_ROWS: usize = 1 << 22;

/// Samples one launch takes: `rows` holds this times the coils and the object rows.
fn samples_per_launch(p: &Program, grid: &Grid, n_coils: usize) -> usize {
    let longest = p.readouts.iter().flat_map(|r| &r.segments);
    let longest = longest.map(|s| s.end - s.first).max().unwrap_or(1);
    longest.min(MAX_ROWS / (n_coils * grid.cells.0)).max(1)
}

fn seen_bytes(grid: &Grid) -> usize {
    aligned(grid.cells.0 * grid.cells.1 * 8)
}

/// Bytes of the workspace: `seen` complex64 `(cell,)`, then the row sums.
pub fn work_bytes(p: &Program, grid: &Grid, n_coils: usize) -> usize {
    seen_bytes(grid) + 16 * samples_per_launch(p, grid, n_coils) * n_coils * grid.cells.0
}

/// Adds the coherence whose amplitudes `sq_see` left in `seen` to the samples of segment `s` of `r`,
/// which start at `first`; `row` is its first row of `samples`.
pub fn add(
    f: &Frame<'_>,
    (r, s, seen): (&Readout, &Segment, &Seen),
    pose: usize,
    (row, first): (usize, usize),
) -> Result<()> {
    let [_, t2, pd, adc, ppm, _, _] = f.b.maps.map(Arg::P);
    let (ny, k) = (f.grid.cells.0, f.samples(row));
    let rows = Arg::P(f.b.work + seen_bytes(f.grid) as u64);
    let step = samples_per_launch(f.p, f.grid, f.n_coils);
    for from in (s.first..s.end).step_by(step) {
        let count = step.min(s.end - from);
        let mut a = vec![
            Arg::P(f.b.work),
            t2,
            pd,
            adc,
            ppm,
            f.block(f.b.maps[5], pose, 4),
            Arg::P(f.b.t2_prime),
            Arg::P(f.b.cycles),
            f.block(f.b.coils, pose * f.n_coils, 8),
            k,
            rows,
            u(f.cells()),
            u(f.n_coils),
            u(from),
            u(count),
            Arg::D(seen.tau),
            Arg::D(seen.b),
            Arg::D(s.mid_s),
        ];
        a.extend(s.grad.map(Arg::D));
        a.extend([
            Arg::D(FRAC_PI_2 - r.phase_rad),
            Arg::P(f.b.place),
            f.pose(pose),
            f.warp(pose),
        ]);
        a.extend(seen.bt.map(Arg::D));
        a.push(Arg::P(f.b.spread));
        let n = f.n_coils.div_ceil(COIL_GROUP) * ny * count;
        f.l.run("sq_readout", grid_checked(n)?, BLOCK, &mut a)?;
        let mut a = [
            rows,
            k,
            Arg::P(f.b.out + (first * 8) as u64),
            u(ny),
            u(f.n_coils),
            u(f.p.samples()),
            u(from),
            u(count),
            Arg::D(f.grid.scale()),
            Arg::D(f.mirror),
        ];
        f.l.run("sq_sum", grid_checked(f.n_coils * count)?, BLOCK, &mut a)?;
    }
    Ok(())
}
