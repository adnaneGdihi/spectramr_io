//! A play on the device: its cells in shares that the workspace has room for (`room.rs`), and in each the
//! layers one pass after another.

use super::room::{Room, share};
use super::waves::Lines;
use super::{BLOCK, Buffers, MODULE, Pass, Steps, lines, run};
use crate::backend::cuda::runtime::common::{grid_checked, u};
use crate::backend::cuda::runtime::rt::{Arg, Launch};
use crate::core::error::Result;
use crate::kernels::sequence::{Graph, Grid, Layer, Poses, combinable};
use crate::pulseq::Program;

/// Plays into `out` `(coil, sample)`, zeroed by the caller; `status` holds the maps' error flags.
/// `layers` is empty for a plain play, and `capacity` of them fit into `amp` and `coef`. `taken`
/// names the readouts to sample, all by default; the samples of the others stay 0. `direct` sums the
/// cells for every sample.
#[allow(clippy::too_many_arguments)]
pub fn play(
    p: &Program,
    g: &Graph,
    steps: &Steps,
    grid: &Grid,
    motion: &Poses,
    layers: &[Layer],
    frame: (i32, u64),
    n_coils: usize,
    capacity: usize,
    taken: Option<&[bool]>,
    direct: bool,
    spin_of: &[usize],
    mut b: Buffers,
) -> Result<()> {
    let l = Launch::new(&MODULE, frame.0, frame.1)?;
    let cells = grid.cells.0 * grid.cells.1;
    let mut a = b.maps.map(Arg::P).to_vec();
    a.extend([Arg::P(b.t2_prime), Arg::P(b.status), u(cells)]);
    l.run("sq_check", grid_checked(cells)?, BLOCK, &mut a)?;
    if b.occupied == 0 {
        return Ok(());
    }
    l.zero(b.cycles, cells * 8)?;
    let field = grid.concomitant.is_some();
    let cells_at_once = match direct {
        true => b.occupied,
        false => share(p, g, motion, field, n_coils, b.occupied),
    };
    let room = Room::of(p, g, n_coils, cells_at_once);
    let with = (field, b.t2_prime != 0 || b.spread != 0);
    let lines = (!direct).then(|| Lines::of(p, g, motion, taken, room.window, with));
    if cells_at_once < b.occupied {
        b.total = room.at(b.work).end;
        l.zero(b.total, lines::total_bytes(p, n_coils))?;
    }
    let own = [Layer {
        flips: vec![1.0; p.periods.len()],
        mirror_mm: grid.mirror_mm,
    }];
    let combine = combinable(p, grid) && !layers.is_empty();
    let layers = if layers.is_empty() { &own } else { layers };
    for from in (0..b.occupied).step_by(cells_at_once) {
        for chunk in layers.chunks(if combine { capacity.max(1) } else { 1 }) {
            let pass = Pass {
                layers: chunk,
                combine,
                lines: lines.as_ref().map(|l| (l, room)),
                spin_of,
            };
            let part = b.part(from, cells_at_once);
            run(
                &l, p, g, steps, grid, motion, frame.0, n_coils, pass, taken, part,
            )?;
        }
    }
    if b.total != 0 {
        let n = n_coils * p.samples();
        let mut a = [Arg::P(b.total), Arg::P(b.out), u(n)];
        l.run("sq_total", grid_checked(n)?, BLOCK, &mut a)?;
    }
    Ok(())
}
