//! `metal_artifact` on a volume (`metal_artifact_volume`): the 2-D kernel's dipole
//! ([`Params::dipole`]) with its centre drawn over `(D, H, W)` and B0 along the geometry's
//! `b0_axis`. Every source moves by `-df / BW_px` along readout; in a multislice stack it also moves
//! by `-thk df / BW_rf` across slices, so signal is exchanged between slices, and what leaves the
//! stack is dropped. `thk` is the slice thickness, or the pitch when it is not given.
//!
//! Equivalence given the draws: the 2-D kernel's. The splat adds in the owner's `scatter_add_` order,
//! one phase-encode row (all its slices) at a time. Peak memory: the output's row table, and per
//! thread the taps and sums of one `D x W` plane.

use super::super::super::super::core::error::Result;
use super::super::super::super::core::scoped_par::try_for_each_owned;
use super::super::super::metal::{
    MetalArtifact, Params, Parts, Tap, corner_taps, metal_draws, metal_params, sample_axes, splat,
};
use super::super::geometry::Mode;
use super::super::plan::VolPlan;
use super::super::{Vol, VolRun};
use super::{ChemPlan, wrap};

pub(crate) struct MetalPlan {
    pub params: Params,
    /// Each sample's `(z, y, x)` offsets (mm) from its sphere.
    pub axes: Vec<[Vec<f32>; 3]>,
    /// The image axis along B0.
    pub b0: usize,
    /// The excited thickness and the slice pitch (mm).
    pub thk: f32,
    pub pitch: f32,
    /// A multislice stack also moves signal across slices.
    pub across: bool,
}

impl MetalPlan {
    /// The splat corners in use.
    pub(crate) fn corners(&self) -> usize {
        if self.across { 4 } else { 2 }
    }
}

impl VolRun for MetalArtifact {
    fn plan(&self, v: &Vol) -> Result<Option<VolPlan>> {
        let Some(params) = metal_params(self, v.theta)? else {
            return wrap(ChemPlan::Input);
        };
        let [_, _, d, h, w] = v.shape;
        let vox = v.geom.voxel_mm.unwrap_or([1.0; 3]);
        let axes = metal_draws(v.ctx)?
            .iter()
            .map(|(r, z0)| sample_axes(&params, (r, *z0), [d, h, w], vox))
            .collect();
        wrap(ChemPlan::Metal(MetalPlan {
            params,
            axes,
            b0: v.geom.b0_axis,
            thk: v.geom.slice_thickness_mm.unwrap_or(vox[0]) as f32,
            pitch: vox[0] as f32,
            across: v.geom.mode == Mode::Multislice2d,
        }))
    }
}

pub(super) fn run<E: Parts>(p: &MetalPlan, v: &Vol, x: &[E], out: &mut [E]) -> Result<()> {
    let [b, c, d, h, w] = v.shape;
    // The readout rows `(coil, slice)` of each (sample, phase-encode row), which one job fills.
    let mut jobs: Vec<(usize, Vec<&mut [E]>)> = (0..b * h)
        .map(|at| (at, Vec::with_capacity(c * d)))
        .collect();
    for (r, row) in out.chunks_exact_mut(w).enumerate() {
        jobs[r / (c * d * h) * h + r % h].1.push(row);
    }
    try_for_each_owned(jobs, v.threads, |(at, mut rows)| {
        let (s, y) = (at / h, at % h);
        let (keep, taps) = plane(p, &p.axes[s], y);
        let mut src = vec![(0f32, 0f32); d * w];
        let mut acc = src.clone();
        for (coil, rows) in rows.chunks_exact_mut(d).enumerate() {
            for (k, (src, keep)) in src.chunks_mut(w).zip(keep.chunks(w)).enumerate() {
                let from = (((s * c + coil) * d + k) * h + y) * w;
                for ((o, &v), &g) in src.iter_mut().zip(&x[from..]).zip(keep) {
                    *o = v.scale(g).parts();
                }
            }
            splat(&mut acc, &src, taps.iter().map(Vec::as_slice));
            for (row, acc) in rows.iter_mut().zip(acc.chunks(w)) {
                row.iter_mut().zip(acc).for_each(|(o, &a)| *o = E::of(a));
            }
        }
        Ok(())
    })
}

/// The kept fractions and corner taps of the `D x W` sources of phase-encode row `y`.
fn plane(p: &MetalPlan, [zs, ys, xs]: &[Vec<f32>; 3], y: usize) -> (Vec<f32>, Vec<Vec<Tap>>) {
    let (d, w) = (zs.len(), xs.len());
    let mut keep = Vec::with_capacity(d * w);
    let mut taps = vec![Vec::with_capacity(d * w); p.corners()];
    for (k, &z) in zs.iter().enumerate() {
        for (j, &x) in xs.iter().enumerate() {
            let (hz, kept) = p.params.dipole([z, ys[y], x], p.b0, p.thk);
            keep.push(kept);
            let (shift, dz) = p.params.shifts(hz, p.thk, p.pitch);
            let dz = if p.across { dz } else { 0.0 };
            let corners = corner_taps((k, j), (d, w), (shift, dz));
            taps.iter_mut().zip(corners).for_each(|(t, v)| t.push(v));
        }
    }
    (keep, taps)
}
