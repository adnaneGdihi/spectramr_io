//! Layers that share a program, its state graph and their maps, and differ in their flip angles:
//! the bins of a slice profile, each standing for the two at `+-mirror_mm` about the slice.

use super::{C32, Graph, Grid, Object, Poses, play_posed};
use crate::core::error::Result;
use crate::pulseq::Program;

/// One flip factor per period, and the distance from the slice position.
#[derive(Clone, Debug)]
pub struct Layer {
    pub flips: Vec<f64>,
    pub mirror_mm: f64,
}

impl Layer {
    /// `p` with this layer's flip angles.
    pub fn program(&self, p: &Program) -> Program {
        let mut out = p.clone();
        for (period, f) in out.periods.iter_mut().zip(&self.flips) {
            period.flip_deg *= f;
        }
        out
    }
}

/// Whether the layers can be summed ahead of the readouts: `kz` then has to be the same for every
/// sample of a readout, and without a concomitant field nothing else tells them apart.
pub fn combinable(p: &Program, grid: &Grid) -> bool {
    grid.concomitant.is_none()
        && p.readouts.iter().all(|r| {
            let z = r.q.first().map_or(0.0, |q| q[2]);
            r.q.iter().all(|q| (q[2] - z).abs() <= 1e-6)
        })
}

/// [`play_posed`] summed over `layers`.
#[allow(clippy::too_many_arguments)]
pub fn play_layers(
    p: &Program,
    graph: &Graph,
    grid: &Grid,
    poses: &Poses,
    object: &Object<'_>,
    t2_prime_ms: Option<&[f32]>,
    warp: Option<&[f32]>,
    coils: &[C32],
    layers: &[Layer],
    threads: usize,
) -> Result<Vec<C32>> {
    let mut out: Vec<C32> = Vec::new();
    for layer in layers {
        let grid = Grid {
            mirror_mm: layer.mirror_mm,
            ..*grid
        };
        let p = layer.program(p);
        let part = play_posed(
            &p,
            graph,
            &grid,
            poses,
            object,
            t2_prime_ms,
            warp,
            coils,
            threads,
        )?;
        if out.is_empty() {
            out = part;
        } else {
            out.iter_mut().zip(part).for_each(|(o, v)| *o += v);
        }
    }
    Ok(out)
}
