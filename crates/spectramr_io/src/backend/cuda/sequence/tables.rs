//! The host tables the kernels of the sequence engine read.

use super::steps::Steps;
use crate::kernels::sequence::{Graph, Grid, Poses};
use crate::pulseq::Program;

/// The host tables the kernels read.
pub struct Tables {
    /// `[seconds, gx, gy, gz]` of every period, in play order.
    pub nodes: Vec<f64>,
    /// `[src, flags, dst, to]` of every period ([`Steps`]), and its diffusion weighting.
    pub routes: Vec<i32>,
    pub route_b: Vec<f32>,
    /// The tensor of every route's weighting, `[xx, yy, zz, xy, xz, yz]`.
    pub route_bt: Vec<f32>,
    /// The first row of every chunk of `routes`, and the end of the last.
    pub chunks: Vec<i32>,
    /// `[kx, ky, kz, weight, t]` per sample of every coherence a readout sees.
    pub samples: Vec<f64>,
    pub place: Vec<f64>,
    /// `[kx, ky, kz, tau]` of the states of every period.
    pub keys: Vec<f64>,
    /// `[R row by row, d]` of every pose; one zero pose stands for a still object.
    pub poses: Vec<f64>,
}

pub fn tables(p: &Program, g: &Graph, steps: &Steps, grid: &Grid, poses: &Poses) -> Tables {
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
        routes: steps.rows.iter().flatten().copied().collect(),
        route_b: steps.b.clone(),
        route_bt: steps.bt.iter().flatten().copied().collect(),
        chunks: steps.chunks.clone(),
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
