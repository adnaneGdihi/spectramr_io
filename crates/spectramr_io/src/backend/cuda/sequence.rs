//! The sequence engine on a CUDA device (`--features cuda`): launches of `sequence.cu` on torch's
//! stream. The state graph is the host's (`kernels/sequence/graph.rs`), uploaded as [`Tables`];
//! torch owns every buffer.

use crate::backend::cuda::runtime::common::{grid_checked, u};
use crate::backend::cuda::runtime::rt::{Arg, Launch, Module};
use crate::core::error::Result;
use crate::kernels::sequence::{Graph, Grid, Poses};
use crate::pulseq::Program;
use std::f64::consts::FRAC_PI_2;

pub(crate) static MODULE: Module = Module {
    name: "sequence.cu",
    source: concat!(include_str!("runtime/rng.cu"), include_str!("sequence.cu")),
    kernels: &[
        "sq_check",
        "sq_pose",
        "sq_rotate",
        "sq_cycles",
        "sq_route",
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

/// The host tables the kernels read.
pub struct Tables {
    /// `[seconds, gx, gy, gz]` of every period, in play order.
    pub nodes: Vec<f64>,
    /// `[src, from, dst, to]` of every period, and its diffusion weighting.
    pub routes: Vec<i32>,
    pub route_b: Vec<f32>,
    /// `[kx, ky, kz, weight, t]` per sample of every coherence a readout sees.
    pub samples: Vec<f64>,
    pub place: Vec<f64>,
    /// `[kx, ky, kz, tau]` of the states of every period.
    pub keys: Vec<f64>,
    /// `[R row by row, d]` of every pose; one zero pose stands for a still object.
    pub poses: Vec<f64>,
}

pub fn tables(p: &Program, g: &Graph, grid: &Grid, poses: &Poses) -> Tables {
    let routes = || g.routes.iter().flatten();
    let mut samples = Vec::new();
    for (r, seen) in p.readouts.iter().zip(&g.seen) {
        for s in seen {
            for (q, t) in r.q.iter().zip(&r.t_s) {
                let k: [f64; 3] = std::array::from_fn(|a| s.k[a] + q[a]);
                samples.extend([k[0], k[1], k[2], grid.response(k), *t]);
            }
        }
    }
    let (ny, nx) = grid.matrix;
    Tables {
        nodes: p
            .periods
            .iter()
            .flat_map(|p| p.nodes.iter().flatten().copied())
            .collect(),
        routes: routes()
            .flat_map(|r| [r.src as i32, r.from.into(), r.dst as i32, r.to.into()])
            .collect(),
        route_b: routes().map(|r| r.b).collect(),
        samples,
        keys: g.keys.iter().flatten().flatten().copied().collect(),
        poses: if poses.poses.is_empty() {
            vec![0.0; 12]
        } else {
            poses
                .poses
                .iter()
                .flat_map(|p| p.rot.iter().flatten().chain(&p.d).copied())
                .collect()
        },
        place: vec![
            grid.cells.1 as f64,
            ny as f64,
            nx as f64,
            (grid.cells.0 / ny) as f64,
            grid.fov_mm.0 * 1e-3,
            grid.fov_mm.1 * 1e-3,
            grid.offset_mm * 1e-3,
            grid.field_t,
            grid.concomitant.map_or(3.0, |a| a as usize as f64),
        ],
    }
}

/// Device addresses: the seven maps and T2' (0 for none), the coil maps, the [`Tables`], and the
/// scratch and output buffers `amp`, `next` `(states, 3, cell)`, `cycles` `(cell,)`, `rows`
/// ([`rows_len`]).
#[derive(Clone, Copy)]
pub struct Buffers {
    pub maps: [u64; 7],
    pub t2_prime: u64,
    pub coils: u64,
    pub nodes: u64,
    pub routes: u64,
    pub route_b: u64,
    pub samples: u64,
    pub place: u64,
    pub keys: u64,
    pub poses: u64,
    pub amp: u64,
    pub next: u64,
    pub cycles: u64,
    pub rows: u64,
    pub status: u64,
    pub out: u64,
}

/// Plays into `out` `(coil, sample)`, zeroed by the caller; `status` holds the maps' error flags.
pub fn play(
    p: &Program,
    g: &Graph,
    grid: &Grid,
    motion: &Poses,
    (device, stream): (i32, u64),
    n_coils: usize,
    b: Buffers,
) -> Result<()> {
    let l = Launch::new(&MODULE, device, stream)?;
    let cells = grid.cells.0 * grid.cells.1;
    let per_cell = grid_checked(cells)?;
    let [t1, t2, pd, adc, ppm, b0, b1] = b.maps.map(Arg::P);
    let (mut amp, mut next) = (b.amp, b.next);
    let mut a = [
        t1,
        t2,
        pd,
        adc,
        ppm,
        b0,
        b1,
        Arg::P(b.t2_prime),
        Arg::P(amp),
        Arg::P(b.status),
        u(cells),
    ];
    l.run("sq_check", per_cell, BLOCK, &mut a)?;
    // The pose table's address, 0 for a still object; b0, b1 and coils hold a block per pose.
    let table = |i: usize| match motion.poses.is_empty() {
        true => 0,
        false => b.poses + (i * 96) as u64,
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
    let (mut node, mut route, mut sample, mut first) = (0, 0, 0, 0);
    let mut states = 1;
    let step = samples_per_launch(p, grid, n_coils);
    let mut pose = p.periods.first().and_then(|p| motion.of(p)).unwrap_or(0);
    let mut key = 0;
    for ((period, routes), keys) in p.periods.iter().zip(&g.routes).zip(&g.keys) {
        let next_pose = motion.of(period).unwrap_or(0);
        if next_pose != pose {
            let mut a = [
                Arg::P(amp),
                pd,
                block(b.maps[5], pose, 4),
                block(b.maps[5], next_pose, 4),
                Arg::P(b.keys + (key * 32) as u64),
                u(cells),
                u(keys.len()),
                Arg::P(table(pose)),
                Arg::P(table(next_pose)),
                Arg::P(b.place),
            ];
            l.run("sq_pose", per_cell, BLOCK, &mut a)?;
            pose = next_pose;
        }
        key += keys.len();
        let mut a = [
            Arg::P(amp),
            block(b.maps[6], pose, 4),
            pd,
            u(cells),
            u(states),
            Arg::D(period.flip_deg),
            Arg::D(period.phase_rad),
        ];
        l.run("sq_rotate", per_cell, BLOCK, &mut a)?;
        cycles(0, 0, true, pose)?;
        let mut done = 0;
        for i in period.readouts.clone() {
            let r = &p.readouts[i];
            let ns = r.t_s.len();
            for s in &r.segments {
                cycles(node + done, node + s.nodes, false, pose)?;
                done = s.nodes;
                for (j, seen) in g.seen[i].iter().enumerate() {
                    let state = 3 * seen.state as usize + seen.from as usize;
                    let k = Arg::P(b.samples + ((sample + j * ns) * 40) as u64);
                    for from in (s.first..s.end).step_by(step) {
                        let count = step.min(s.end - from);
                        let mut a = [
                            Arg::P(amp + (state * cells * 8) as u64),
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
        states = routes.iter().map(|r| r.dst as usize + 1).max().unwrap_or(1);
        let mut a = [
            Arg::P(amp),
            Arg::P(next),
            t1,
            t2,
            adc,
            pd,
            Arg::P(b.cycles),
            Arg::P(b.routes),
            Arg::P(b.route_b),
            u(cells),
            u(route),
            u(route + routes.len()),
            u(states),
            Arg::D(period.dt_s),
        ];
        l.run("sq_route", per_cell, BLOCK, &mut a)?;
        route += routes.len();
        std::mem::swap(&mut amp, &mut next);
    }
    Ok(())
}

/// Adds the host's noise draws of `seed` to `out`; `std` float32 holds one level per sample.
pub fn noise(
    p: &Program,
    (device, stream): (i32, u64),
    n_coils: usize,
    seed: u64,
    std: u64,
    out: u64,
) -> Result<()> {
    let l = Launch::new(&MODULE, device, stream)?;
    let n = p.samples();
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
