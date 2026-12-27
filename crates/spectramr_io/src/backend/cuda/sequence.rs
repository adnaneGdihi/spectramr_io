//! The sequence engine on a CUDA device (`--features cuda`): launches of `sequence.cu` on torch's
//! stream. The state graph is the host's (`kernels/sequence/graph.rs`), uploaded as [`Tables`];
//! torch owns every buffer.

use crate::backend::cuda::runtime::common::{grid_checked, u};
use crate::backend::cuda::runtime::rt::{Arg, Launch, Module};
use crate::core::error::Result;
use crate::kernels::sequence::{Graph, Grid, Layer, Poses, combinable};
use crate::pulseq::Program;
use std::f64::consts::{FRAC_PI_2, TAU};

mod steps;
mod tables;
pub use steps::Steps;
pub use tables::{Tables, tables};

pub(crate) static MODULE: Module = Module {
    name: "sequence.cu",
    source: concat!(
        include_str!("runtime/rng.cu"),
        include_str!("sequence.cu"),
        include_str!("sequence/step.cu")
    ),
    kernels: &[
        "sq_check",
        "sq_start",
        "sq_pose",
        "sq_coef",
        "sq_relax",
        "sq_see",
        "sq_cycles",
        "sq_step",
        "sq_readout",
        "sq_sum",
        "sq_noise",
    ],
};

const BLOCK: u32 = 256;
/// `COIL_GROUP` of `sequence.cu`.
const COIL_GROUP: usize = 8;
/// Bound on the row sums held at once, in complex128 values (64 MB).
const MAX_ROWS: usize = 1 << 22;

/// Samples one readout launch takes. `rows` holds this times the coils and the object rows.
fn samples_per_launch(p: &Program, grid: &Grid, n_coils: usize) -> usize {
    let longest = p.readouts.iter().flat_map(|r| &r.segments);
    let longest = longest.map(|s| s.end - s.first).max().unwrap_or(1);
    longest.min(MAX_ROWS / (n_coils * grid.cells.0)).max(1)
}

/// The length of [`Buffers::rows`], in complex128 values.
pub fn rows_len(p: &Program, grid: &Grid, n_coils: usize) -> usize {
    samples_per_launch(p, grid, n_coils) * n_coils * grid.cells.0
}

/// Device addresses: the seven maps and T2' (0 for none), the coil maps, the [`Tables`], and the
/// scratch and output buffers: `at` int32 `(occupied,)`, the cells that hold something, in order;
/// `amp`, `next` `(held, 3, occupied)`, `cycles` `(cell,)`, `coef` float4 `(layers + 1, occupied)`,
/// the last row for the relaxation, `seen` complex64 `(cell,)`, zeroed, `rows` ([`rows_len`]).
#[derive(Clone, Copy)]
pub struct Buffers {
    pub maps: [u64; 7],
    pub t2_prime: u64,
    /// `(3, cell)` float32 intravoxel spread, Hz; 0 for none.
    pub spread: u64,
    pub coils: u64,
    pub nodes: u64,
    pub routes: u64,
    pub route_b: u64,
    pub route_bt: u64,
    pub chunks: u64,
    /// `(pose, 9, cell)` float32 of a nonlinear gradient, 0 for none.
    pub warp: u64,
    pub samples: u64,
    pub place: u64,
    pub keys: u64,
    pub poses: u64,
    pub at: u64,
    pub occupied: usize,
    pub amp: u64,
    pub next: u64,
    pub cycles: u64,
    pub coef: u64,
    pub seen: u64,
    pub rows: u64,
    pub status: u64,
    pub out: u64,
}

/// The layers one pass carries through the program: `combine`d ahead of the readouts, or a single
/// one whose mirrored pair is summed with the readouts.
struct Pass<'a> {
    layers: &'a [Layer],
    combine: bool,
}

/// Plays into `out` `(coil, sample)`, zeroed by the caller; `status` holds the maps' error flags.
/// `layers` is empty for a plain play, and `capacity` of them fit into `amp` and `coef`. `taken`
/// names the readouts to sample, all by default; the samples of the others stay 0.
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
    b: Buffers,
) -> Result<()> {
    if layers.is_empty() {
        let own = [Layer {
            flips: vec![1.0; p.periods.len()],
            mirror_mm: grid.mirror_mm,
        }];
        let pass = Pass {
            layers: &own,
            combine: false,
        };
        return run(p, g, steps, grid, motion, frame, n_coils, pass, taken, b);
    }
    let combine = combinable(p, grid);
    for chunk in layers.chunks(if combine { capacity.max(1) } else { 1 }) {
        let pass = Pass {
            layers: chunk,
            combine,
        };
        run(p, g, steps, grid, motion, frame, n_coils, pass, taken, b)?;
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn run(
    p: &Program,
    g: &Graph,
    steps: &Steps,
    grid: &Grid,
    motion: &Poses,
    (device, stream): (i32, u64),
    n_coils: usize,
    pass: Pass<'_>,
    taken: Option<&[bool]>,
    b: Buffers,
) -> Result<()> {
    let l = Launch::new(&MODULE, device, stream)?;
    let cells = grid.cells.0 * grid.cells.1;
    let per_cell = grid_checked(cells)?;
    let [t1, t2, pd, adc, ppm, b0, b1] = b.maps.map(Arg::P);
    // Every layer has its amplitudes; a step writes into the spare set, which then changes
    // places with the layer's.
    let n = b.occupied;
    let (per_occupied, at) = (grid_checked(n)?, Arg::P(b.at));
    let size = 3 * n * g.held * 8;
    let mut amps: Vec<u64> = (0..pass.layers.len())
        .map(|k| b.amp + (k * size) as u64)
        .collect();
    let mut spare = b.next;
    let coef = |k: usize| Arg::P(b.coef + (k * n * 16) as u64);
    let relax = coef(pass.layers.len());
    let mirror = match pass.combine {
        true => 0.0,
        false => pass.layers[0].mirror_mm * 1e-3,
    };
    let (t2_prime, status) = (Arg::P(b.t2_prime), Arg::P(b.status));
    let mut a = [t1, t2, pd, adc, ppm, b0, b1, t2_prime, status, u(cells)];
    l.run("sq_check", per_cell, BLOCK, &mut a)?;
    if n == 0 {
        return Ok(());
    }
    for &amp in &amps {
        l.run("sq_start", per_occupied, BLOCK, &mut [Arg::P(amp), u(n)])?;
    }
    // The pose table's address, 0 for a still object; b0, b1 and coils hold a block per pose.
    let table = |i: usize| match motion.poses.is_empty() {
        true => 0,
        false => b.poses + (i * 96) as u64,
    };
    let warp = |i: usize| match b.warp {
        0 => Arg::P(0),
        base => Arg::P(base + (i * 9 * cells * 4) as u64),
    };
    let block = |base: u64, i: usize, size: usize| Arg::P(base + (i * cells * size) as u64);
    let cycles = |first: usize, end: usize, reset: bool, pose: usize| -> Result<()> {
        if grid.concomitant.is_none() && !reset {
            return Ok(());
        }
        let mut a = [
            Arg::P(b.cycles),
            Arg::P(b.nodes),
            pd,
            u(cells),
            u(first),
            u(end),
            Arg::U(u32::from(reset)),
            Arg::P(b.place),
            Arg::P(table(pose)),
        ];
        l.run("sq_cycles", per_cell, BLOCK, &mut a)
    };
    // The flip angles and pose `coef` holds, and the time and pose of `relax`: a train of equal
    // periods computes them once.
    let mut turned: Vec<Option<(u64, usize)>> = vec![None; pass.layers.len()];
    let mut relaxed = None;
    let (mut node, mut sample, mut first) = (0, 0, 0);
    let step = samples_per_launch(p, grid, n_coils);
    let mut pose = p.periods.first().and_then(|p| motion.of(p)).unwrap_or(0);
    let mut key = 0;
    let periods = p.periods.iter().zip(&g.keys);
    for (index, (period, keys)) in periods.enumerate() {
        let next_pose = motion.of(period).unwrap_or(0);
        if next_pose != pose {
            for &amp in &amps {
                let mut a = [
                    Arg::P(amp),
                    at,
                    u(n),
                    block(b.maps[5], pose, 4),
                    block(b.maps[5], next_pose, 4),
                    Arg::P(b.keys + (key * 32) as u64),
                    u(cells),
                    u(keys.len()),
                    Arg::P(table(pose)),
                    Arg::P(table(next_pose)),
                    Arg::P(b.place),
                    warp(pose),
                    warp(next_pose),
                ];
                l.run("sq_pose", per_occupied, BLOCK, &mut a)?;
            }
            pose = next_pose;
        }
        key += keys.len();
        for (k, layer) in pass.layers.iter().enumerate() {
            let flip = period.flip_deg * layer.flips[index];
            if turned[k].replace((flip.to_bits(), pose)) == Some((flip.to_bits(), pose)) {
                continue;
            }
            let b1 = block(b.maps[6], pose, 4);
            let mut a = [coef(k), b1, at, u(n), Arg::D(flip)];
            l.run("sq_coef", per_occupied, BLOCK, &mut a)?;
        }
        if index == 0 || grid.concomitant.is_some() {
            cycles(0, 0, true, pose)?;
        }
        let mut done = 0;
        for i in period.readouts.clone() {
            let r = &p.readouts[i];
            let ns = r.t_s.len();
            for s in &r.segments {
                cycles(node + done, node + s.nodes, false, pose)?;
                done = s.nodes;
                if taken.is_some_and(|t| !t[i]) {
                    continue;
                }
                for (j, seen) in g.seen[i].iter().enumerate() {
                    let kz = seen.k[2] + r.q.first().map_or(0.0, |q| q[2]);
                    for (k, (layer, &amp)) in pass.layers.iter().zip(&amps).enumerate() {
                        let half = layer.mirror_mm * 1e-3;
                        let share = match pass.combine && half > 0.0 {
                            true => 2.0 * (TAU * kz * half).cos(),
                            false => 1.0,
                        };
                        let mut a = [
                            Arg::P(amp),
                            Arg::P(b.seen),
                            coef(k),
                            at,
                            u(n),
                            u(seen.state as usize),
                            u(seen.from as usize),
                            Arg::D(period.phase_rad),
                            Arg::F(share as f32),
                            Arg::U(u32::from(k > 0)),
                        ];
                        l.run("sq_see", per_occupied, BLOCK, &mut a)?;
                    }
                    let k = Arg::P(b.samples + ((sample + j * ns) * 40) as u64);
                    for from in (s.first..s.end).step_by(step) {
                        let count = step.min(s.end - from);
                        let mut a = [
                            Arg::P(b.seen),
                            t2,
                            pd,
                            adc,
                            ppm,
                            block(b.maps[5], pose, 4),
                            Arg::P(b.t2_prime),
                            Arg::P(b.cycles),
                            block(b.coils, pose * n_coils, 8),
                            k,
                            Arg::P(b.rows),
                            u(cells),
                            u(n_coils),
                            u(from),
                            u(count),
                            Arg::D(seen.tau),
                            Arg::D(seen.b),
                            Arg::D(s.mid_s),
                            Arg::D(s.grad[0]),
                            Arg::D(s.grad[1]),
                            Arg::D(s.grad[2]),
                            Arg::D(FRAC_PI_2 - r.phase_rad),
                            Arg::P(b.place),
                            Arg::P(table(pose)),
                            warp(pose),
                            Arg::D(seen.bt[0]),
                            Arg::D(seen.bt[1]),
                            Arg::D(seen.bt[2]),
                            Arg::D(seen.bt[3]),
                            Arg::D(seen.bt[4]),
                            Arg::D(seen.bt[5]),
                            Arg::P(b.spread),
                        ];
                        let n = n_coils.div_ceil(COIL_GROUP) * grid.cells.0 * count;
                        l.run("sq_readout", grid_checked(n)?, BLOCK, &mut a)?;
                        let mut a = [
                            Arg::P(b.rows),
                            k,
                            Arg::P(b.out + (first * 8) as u64),
                            u(grid.cells.0),
                            u(n_coils),
                            u(p.samples()),
                            u(from),
                            u(count),
                            Arg::D(grid.scale()),
                            Arg::D(mirror),
                        ];
                        l.run("sq_sum", grid_checked(n_coils * count)?, BLOCK, &mut a)?;
                    }
                }
            }
            sample += g.seen[i].len() * ns;
            first += ns;
        }
        cycles(node + done, node + period.nodes.len(), false, pose)?;
        node += period.nodes.len();
        let dt = period.dt_s;
        if grid.concomitant.is_some() || relaxed.replace(dt.to_bits()) != Some(dt.to_bits()) {
            let mut a = [relax, t1, t2, Arg::P(b.cycles), at, u(n), Arg::D(dt)];
            l.run("sq_relax", per_occupied, BLOCK, &mut a)?;
        }
        let chunks = &steps.periods[index];
        let threads = chunks.len() * n;
        for (k, amp) in amps.iter_mut().enumerate() {
            let mut a = [
                Arg::P(*amp),
                Arg::P(spare),
                coef(k),
                relax,
                adc,
                at,
                Arg::P(b.routes),
                Arg::P(b.route_b),
                Arg::P(b.chunks + (chunks.start * 4) as u64),
                u(n),
                u(cells),
                u(threads),
                Arg::D(period.phase_rad),
                Arg::P(b.route_bt),
                warp(pose),
            ];
            l.run("sq_step", grid_checked(threads)?, BLOCK, &mut a)?;
            std::mem::swap(amp, &mut spare);
        }
    }
    Ok(())
}

/// Adds the host's noise draws of `seed` to `out` `(coil, n)`; `std` float32 holds one level per
/// sample.
pub fn noise(
    n: usize,
    (device, stream): (i32, u64),
    n_coils: usize,
    seed: u64,
    std: u64,
    out: u64,
) -> Result<()> {
    let l = Launch::new(&MODULE, device, stream)?;
    let mut a = [
        Arg::P(out),
        Arg::P(std),
        u(n_coils),
        u(n),
        Arg::U(seed as u32),
        Arg::U((seed >> 32) as u32),
    ];
    l.run("sq_noise", grid_checked(n_coils * n)?, BLOCK, &mut a)
}
