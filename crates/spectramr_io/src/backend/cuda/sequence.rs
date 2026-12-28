//! The sequence engine on a CUDA device (`--features cuda`): launches of `sequence.cu` on torch's
//! stream. The state graph is the host's (`kernels/sequence/graph.rs`), uploaded as [`Tables`];
//! torch owns every buffer.

use crate::backend::cuda::runtime::common::{grid_checked, u};
use crate::backend::cuda::runtime::rt::{Arg, Launch, Module};
use crate::core::error::Result;
use crate::kernels::sequence::{Graph, Grid, Layer, Poses, combinable};
use crate::pulseq::Program;
use std::f64::consts::TAU;

mod direct;
mod lines;
mod steps;
mod tables;
mod waves;
pub use steps::Steps;
pub use tables::{Tables, tables};

pub(crate) static MODULE: Module = Module {
    name: "sequence.cu",
    source: concat!(
        include_str!("runtime/rng.cu"),
        include_str!("sequence.cu"),
        include_str!("sequence/step.cu"),
        include_str!("sequence/lines.cu")
    ),
    kernels: &[
        "sq_check",
        "sq_start",
        "sq_pose",
        "sq_coef",
        "sq_spin",
        "sq_relax",
        "sq_see",
        "sq_see_spun",
        "sq_cycles",
        "sq_step",
        "sq_step_spun",
        "sq_readout",
        "sq_sum",
        "sq_line",
        "sq_basis",
        "sq_put",
        "sq_noise",
    ],
};

const BLOCK: u32 = 256;

/// Bytes of the workspace a play needs, for the matrix products or the `direct` sum.
pub fn work_bytes(
    p: &Program,
    g: &Graph,
    grid: &Grid,
    n_coils: usize,
    occupied: usize,
    direct: bool,
) -> usize {
    match direct {
        true => direct::work_bytes(p, grid, n_coils),
        false => lines::work_bytes(p, g, n_coils, occupied),
    }
}

/// Device addresses: the seven maps and T2' (0 for none), the coil maps, the [`Tables`], and the
/// scratch and output buffers: `at` int32 `(occupied,)`, the cells that hold something, in order;
/// `amp`, `next` `(held, 3, evolved)`, `cycles` `(cell,)`, `coef` float4 `(layers + 1, evolved)`,
/// the last row for the relaxation, `work` ([`work_bytes`]).
#[derive(Clone, Copy)]
pub struct Buffers {
    pub maps: [u64; 7],
    pub t2_prime: u64,
    /// `(3, cell)` float32 intravoxel spread, Hz; 0 for none.
    pub spread: u64,
    pub coils: u64,
    /// `(kind, 2, cell)` complex64, the table of `kernels::sequence::Spins`; 0 for flip angles.
    pub spins: u64,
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
    /// The cells whose amplitudes are followed, int32 `(evolved,)`: `at` itself, or one for each set of
    /// equal T1, T2, ADC and B1. `of` int32 `(occupied,)` then names the one a cell evolves as, else 0.
    pub rep: u64,
    pub evolved: usize,
    pub of: u64,
    pub amp: u64,
    pub next: u64,
    pub cycles: u64,
    pub coef: u64,
    pub work: u64,
    pub status: u64,
    pub out: u64,
}

/// What every launch of a pass shares.
struct Frame<'a> {
    l: &'a Launch,
    device: i32,
    p: &'a Program,
    grid: &'a Grid,
    motion: &'a Poses,
    n_coils: usize,
    /// Half the distance (m) of two mirrored layers that are summed with the readouts, or 0.
    mirror: f64,
    b: Buffers,
}

impl Frame<'_> {
    fn cells(&self) -> usize {
        self.grid.cells.0 * self.grid.cells.1
    }

    /// The table of pose `i`, 0 for a still object.
    fn pose(&self, i: usize) -> Arg {
        Arg::P(match self.motion.poses.is_empty() {
            true => 0,
            false => self.b.poses + (i * 96) as u64,
        })
    }

    fn warp(&self, i: usize) -> Arg {
        Arg::P(match self.b.warp {
            0 => 0,
            base => base + (i * 9 * self.cells() * 4) as u64,
        })
    }

    /// Block `i` of a map of `size` bytes a cell: b0, b1 and the coils hold one per pose.
    fn block(&self, base: u64, i: usize, size: usize) -> Arg {
        Arg::P(base + (i * self.cells() * size) as u64)
    }

    fn samples(&self, row: usize) -> Arg {
        Arg::P(self.b.samples + (row * 40) as u64)
    }
}

/// The layers one pass carries through the program: `combine`d ahead of the readouts, or a single
/// one whose mirrored pair is summed with the readouts.
#[derive(Clone, Copy)]
struct Pass<'a> {
    layers: &'a [Layer],
    combine: bool,
    direct: bool,
    /// The kind of pulse of every period in `Buffers::spins`, which it is read for alone.
    spin_of: &'a [usize],
}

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
            direct,
            spin_of,
        };
        return run(p, g, steps, grid, motion, frame, n_coils, pass, taken, b);
    }
    let combine = combinable(p, grid);
    for chunk in layers.chunks(if combine { capacity.max(1) } else { 1 }) {
        let pass = Pass {
            layers: chunk,
            combine,
            direct,
            spin_of,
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
    let n = b.evolved;
    let (per_evolved, at) = (grid_checked(n)?, Arg::P(b.rep));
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
        l.run("sq_start", per_evolved, BLOCK, &mut [Arg::P(amp), u(n)])?;
    }
    let f = Frame {
        l: &l,
        device,
        p,
        grid,
        motion,
        n_coils,
        mirror,
        b,
    };
    let mut sums = match pass.direct {
        true => {
            l.zero(b.work, cells * 8)?;
            None
        }
        false => Some(lines::Sums::new(&f, g, taken)?),
    };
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
            f.pose(pose),
        ];
        l.run("sq_cycles", per_cell, BLOCK, &mut a)
    };
    // The flip angles and pose `coef` holds, and the time and pose of `relax`: a train of equal
    // periods computes them once.
    let mut turned: Vec<Option<(u64, usize)>> = vec![None; pass.layers.len()];
    let (see, step) = match b.spins {
        0 => ("sq_see", "sq_step"),
        _ => ("sq_see_spun", "sq_step_spun"),
    };
    let mut relaxed = None;
    let (mut node, mut sample, mut first) = (0, 0, 0);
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
                    f.block(b.maps[5], pose, 4),
                    f.block(b.maps[5], next_pose, 4),
                    Arg::P(b.keys + (key * 32) as u64),
                    u(cells),
                    u(keys.len()),
                    f.pose(pose),
                    f.pose(next_pose),
                    Arg::P(b.place),
                    f.warp(pose),
                    f.warp(next_pose),
                ];
                l.run("sq_pose", per_evolved, BLOCK, &mut a)?;
            }
            pose = next_pose;
        }
        key += keys.len();
        if b.spins != 0 {
            let (kind, phase) = (pass.spin_of[index], period.phase_rad);
            if turned[0].replace((phase.to_bits(), kind)) != Some((phase.to_bits(), kind)) {
                let mut a = [
                    coef(0),
                    f.block(b.spins, 2 * kind, 8),
                    at,
                    u(n),
                    u(cells),
                    Arg::D(phase),
                ];
                l.run("sq_spin", per_evolved, BLOCK, &mut a)?;
            }
        }
        let flipped = pass.layers.iter().filter(|_| b.spins == 0);
        for (k, layer) in flipped.enumerate() {
            let flip = period.flip_deg * layer.flips[index];
            if turned[k].replace((flip.to_bits(), pose)) == Some((flip.to_bits(), pose)) {
                continue;
            }
            let b1 = f.block(b.maps[6], pose, 4);
            let mut a = [coef(k), b1, at, u(n), Arg::D(flip)];
            l.run("sq_coef", per_evolved, BLOCK, &mut a)?;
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
                    // The lines hold the occupied cells, the direct sum reads all of them.
                    let (seen_at, cell_of) = match &sums {
                        Some(sums) => (sums.next(), Arg::P(0)),
                        None => (Arg::P(b.work), Arg::P(b.at)),
                    };
                    let kz = seen.k[2] + r.q.first().map_or(0.0, |q| q[2]);
                    for (k, (layer, &amp)) in pass.layers.iter().zip(&amps).enumerate() {
                        let half = layer.mirror_mm * 1e-3;
                        let share = match pass.combine && half > 0.0 {
                            true => 2.0 * (TAU * kz * half).cos(),
                            false => 1.0,
                        };
                        let mut a = [
                            Arg::P(amp),
                            seen_at,
                            coef(k),
                            cell_of,
                            Arg::P(b.of),
                            u(b.occupied),
                            u(n),
                            u(seen.state as usize),
                            u(seen.from as usize),
                            Arg::D(period.phase_rad),
                            Arg::F(share as f32),
                            Arg::U(u32::from(k > 0)),
                        ];
                        l.run(see, grid_checked(b.occupied)?, BLOCK, &mut a)?;
                    }
                    match &mut sums {
                        Some(sums) => sums.written()?,
                        None => {
                            let row = sample + j * ns;
                            direct::add(&f, (r, s, seen), pose, (row, first))?;
                        }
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
            l.run("sq_relax", per_evolved, BLOCK, &mut a)?;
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
                f.warp(pose),
            ];
            l.run(step, grid_checked(threads)?, BLOCK, &mut a)?;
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
