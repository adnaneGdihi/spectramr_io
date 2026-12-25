//! The sequence engine on a CUDA device (`--features cuda`): launches of `sequence.cu` on torch's
//! stream. The state graph is the host's (`kernels/sequence/graph.rs`), uploaded as [`Tables`];
//! torch owns every buffer.

use crate::backend::cuda::runtime::common::{grid_checked, u};
use crate::backend::cuda::runtime::rt::{Arg, Launch, Module};
use crate::core::error::Result;
use crate::kernels::sequence::{Graph, Grid};
use crate::pulseq::Program;
use std::f64::consts::FRAC_PI_2;

pub(crate) static MODULE: Module = Module {
    name: "sequence.cu",
    source: concat!(include_str!("runtime/rng.cu"), include_str!("sequence.cu")),
    kernels: &[
        "sq_check",
        "sq_rotate",
        "sq_cycles",
        "sq_route",
        "sq_readout",
        "sq_noise",
    ],
};

const BLOCK: u32 = 256;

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
}

pub fn tables(p: &Program, g: &Graph, grid: &Grid) -> Tables {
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
/// scratch and output buffers `amp`, `next` `(states, 3, cell)`, `cycles` `(cell,)`.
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
    pub amp: u64,
    pub next: u64,
    pub cycles: u64,
    pub status: u64,
    pub out: u64,
}

/// Plays into `out` `(coil, sample)`, zeroed by the caller; `status` holds the maps' error flags.
pub fn play(
    p: &Program,
    g: &Graph,
    grid: &Grid,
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
    let cycles = |first: usize, end: usize, reset: bool| -> Result<()> {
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
        ];
        l.run("sq_cycles", per_cell, BLOCK, &mut a)
    };
    let (mut node, mut route, mut sample, mut first) = (0, 0, 0, 0);
    let mut states = 1;
    for (period, routes) in p.periods.iter().zip(&g.routes) {
        let mut a = [
            Arg::P(amp),
            b1,
            pd,
            u(cells),
            u(states),
            Arg::D(period.flip_deg),
            Arg::D(period.phase_rad),
        ];
        l.run("sq_rotate", per_cell, BLOCK, &mut a)?;
        cycles(0, 0, true)?;
        let mut done = 0;
        for i in period.readouts.clone() {
            let r = &p.readouts[i];
            let ns = r.t_s.len();
            for s in &r.segments {
                cycles(node + done, node + s.nodes, false)?;
                done = s.nodes;
                for (j, seen) in g.seen[i].iter().enumerate() {
                    let state = 3 * seen.state as usize + seen.from as usize;
                    let mut a = [
                        Arg::P(amp + (state * cells * 8) as u64),
                        t2,
                        pd,
                        adc,
                        ppm,
                        b0,
                        Arg::P(b.t2_prime),
                        Arg::P(b.cycles),
                        Arg::P(b.coils),
                        Arg::P(b.samples + ((sample + j * ns) * 40) as u64),
                        Arg::P(b.out + (first * 8) as u64),
                        u(cells),
                        u(n_coils),
                        u(p.samples()),
                        u(s.first),
                        u(s.end - s.first),
                        Arg::D(seen.tau),
                        Arg::D(seen.b),
                        Arg::D(s.mid_s),
                        Arg::D(s.grad[0]),
                        Arg::D(s.grad[1]),
                        Arg::D(s.grad[2]),
                        Arg::D(FRAC_PI_2 - r.phase_rad),
                        Arg::D(grid.scale()),
                        Arg::P(b.place),
                    ];
                    let n = grid_checked(n_coils * (s.end - s.first))?;
                    l.run("sq_readout", n, BLOCK, &mut a)?;
                }
            }
            sample += g.seen[i].len() * ns;
            first += ns;
        }
        cycles(node + done, node + period.nodes.len(), false)?;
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
