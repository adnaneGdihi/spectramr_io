//! The sequence engine on a CUDA device (`--features cuda`): launches of `sequence.cu` on torch's
//! stream. The state graph is the host's (`kernels/sequence/graph.rs`), uploaded as [`Tables`];
//! torch owns every buffer.

use crate::backend::cuda::runtime::common::{grid_checked, u};
use crate::backend::cuda::runtime::rt::{Arg, Launch, Module};
use crate::core::error::Result;
use crate::kernels::sequence::{Graph, Grid, Layer, Poses, Route, combinable};
use crate::pulseq::Program;
use std::f64::consts::{FRAC_PI_2, TAU};

pub(crate) static MODULE: Module = Module {
    name: "sequence.cu",
    source: concat!(include_str!("runtime/rng.cu"), include_str!("sequence.cu")),
    kernels: &[
        "sq_check",
        "sq_pose",
        "sq_coef",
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

/// The routes of one period as `sq_step` reads them, with their diffusion weightings: first the
/// slots of the `states` next states that no route writes (`src` -1), then the routes, `from`
/// flagged with 4 where an earlier route has written the slot.
fn steps(routes: &[Route]) -> (Vec<[i32; 4]>, Vec<f32>, Vec<[f32; 6]>) {
    let mut written = vec![false; 3 * next_states(routes)];
    let slot = |r: &Route| 3 * r.dst as usize + r.to as usize;
    let routed: Vec<[i32; 4]> = routes
        .iter()
        .map(|r| {
            let add = std::mem::replace(&mut written[slot(r)], true);
            [
                r.src as i32,
                i32::from(r.from) | (i32::from(add) << 2),
                r.dst as i32,
                r.to.into(),
            ]
        })
        .collect();
    let empty = written.iter().enumerate().filter(|(_, w)| !**w);
    let mut out: Vec<[i32; 4]> = empty
        .map(|(i, _)| [-1, 0, (i / 3) as i32, (i % 3) as i32])
        .collect();
    let mut weight = vec![0.0; out.len()];
    let mut tensor = vec![[0.0; 6]; out.len()];
    out.extend(routed);
    weight.extend(routes.iter().map(|r| r.b));
    tensor.extend(routes.iter().map(|r| r.bt));
    (out, weight, tensor)
}

fn next_states(routes: &[Route]) -> usize {
    routes.iter().map(|r| r.dst as usize + 1).max().unwrap_or(1)
}

/// The rows of the route table of [`tables`].
pub fn route_rows(g: &Graph) -> usize {
    g.routes.iter().map(|r| steps(r).0.len()).sum()
}

/// The host tables the kernels read.
pub struct Tables {
    /// `[seconds, gx, gy, gz]` of every period, in play order.
    pub nodes: Vec<f64>,
    /// `[src, from, dst, to]` of every period, and its diffusion weighting.
    pub routes: Vec<i32>,
    pub route_b: Vec<f32>,
    /// The tensor of every route's weighting, `[xx, yy, zz, xy, xz, yz]`.
    pub route_bt: Vec<f32>,
    /// `[kx, ky, kz, weight, t]` per sample of every coherence a readout sees.
    pub samples: Vec<f64>,
    pub place: Vec<f64>,
    /// `[kx, ky, kz, tau]` of the states of every period.
    pub keys: Vec<f64>,
    /// `[R row by row, d]` of every pose; one zero pose stands for a still object.
    pub poses: Vec<f64>,
}

pub fn tables(p: &Program, g: &Graph, grid: &Grid, poses: &Poses) -> Tables {
    let (mut routes, mut route_b, mut route_bt) = (Vec::new(), Vec::new(), Vec::new());
    for period in &g.routes {
        let (r, b, t) = steps(period);
        routes.extend(r.into_iter().flatten());
        route_b.extend(b);
        route_bt.extend(t.into_iter().flatten());
    }
    let mut samples = Vec::new();
    for (r, seen) in p.readouts.iter().zip(&g.seen) {
        let pose = poses
            .of(&p.periods[r.period])
            .and_then(|i| poses.current(i));
        for s in seen {
            for (q, t) in r.q.iter().zip(&r.t_s) {
                let k: [f64; 3] = std::array::from_fn(|a| s.k[a] + q[a]);
                let q = pose.map_or(*q, |p| p.turned(*q));
                let own = std::array::from_fn(|a| s.own[a] + q[a]);
                samples.extend([k[0], k[1], k[2], grid.response(own), *t]);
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
        routes,
        route_b,
        route_bt,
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
/// scratch and output buffers `amp`, `next` `(held, 3, cell)`, `cycles` `(cell,)`, `coef` float4
/// `(cell,)`, `seen` complex64 `(cell,)`, `rows`
/// ([`rows_len`]).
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
    /// `(pose, 9, cell)` float32 of a nonlinear gradient, 0 for none.
    pub warp: u64,
    pub samples: u64,
    pub place: u64,
    pub keys: u64,
    pub poses: u64,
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
        return run(p, g, grid, motion, frame, n_coils, pass, taken, b);
    }
    let combine = combinable(p, grid);
    for chunk in layers.chunks(if combine { capacity.max(1) } else { 1 }) {
        let pass = Pass {
            layers: chunk,
            combine,
        };
        run(p, g, grid, motion, frame, n_coils, pass, taken, b)?;
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn run(
    p: &Program,
    g: &Graph,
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
    let size = 3 * cells * g.held * 8;
    let mut amps: Vec<u64> = (0..pass.layers.len())
        .map(|k| b.amp + (k * size) as u64)
        .collect();
    let mut spare = b.next;
    let coef = |k: usize| Arg::P(b.coef + (k * cells * 16) as u64);
    let mirror = match pass.combine {
        true => 0.0,
        false => pass.layers[0].mirror_mm * 1e-3,
    };
    for &amp in &amps {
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
    let (mut node, mut route, mut sample, mut first) = (0, 0, 0, 0);
    let step = samples_per_launch(p, grid, n_coils);
    let mut pose = p.periods.first().and_then(|p| motion.of(p)).unwrap_or(0);
    let mut key = 0;
    let periods = p.periods.iter().zip(&g.routes).zip(&g.keys);
    for (index, ((period, routes), keys)) in periods.enumerate() {
        let next_pose = motion.of(period).unwrap_or(0);
        if next_pose != pose {
            for &amp in &amps {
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
                    warp(pose),
                    warp(next_pose),
                ];
                l.run("sq_pose", per_cell, BLOCK, &mut a)?;
            }
            pose = next_pose;
        }
        key += keys.len();
        for (k, layer) in pass.layers.iter().enumerate() {
            let mut a = [
                coef(k),
                block(b.maps[6], pose, 4),
                u(cells),
                Arg::D(period.flip_deg * layer.flips[index]),
            ];
            l.run("sq_coef", per_cell, BLOCK, &mut a)?;
        }
        cycles(0, 0, true, pose)?;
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
                            pd,
                            u(cells),
                            u(seen.state as usize),
                            u(seen.from as usize),
                            Arg::D(period.phase_rad),
                            Arg::F(share as f32),
                            Arg::U(u32::from(k > 0)),
                        ];
                        l.run("sq_see", per_cell, BLOCK, &mut a)?;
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
        let rows = steps(routes).0.len();
        for (k, amp) in amps.iter_mut().enumerate() {
            let mut a = [
                Arg::P(*amp),
                Arg::P(spare),
                coef(k),
                t1,
                t2,
                adc,
                pd,
                Arg::P(b.cycles),
                Arg::P(b.routes),
                Arg::P(b.route_b),
                u(cells),
                u(route),
                u(route + rows),
                Arg::D(period.dt_s),
                Arg::D(period.phase_rad),
                Arg::P(b.route_bt),
                warp(pose),
            ];
            l.run("sq_step", per_cell, BLOCK, &mut a)?;
            std::mem::swap(amp, &mut spare);
        }
        route += rows;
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
