//! `gradwarp_residual` on a volume (`gradwarp_residual_volume`): the pull-back by the residual
//! displacement `-ε d` of a gradient-nonlinearity correction, `d` the third-order polynomial field on
//! the three axes ([`ResidualSetup::at`]), sampled as `warp_volume` does (trilinear, border,
//! `align_corners`), in both modes. Draw `randn`: 48 normals per sample. Equivalence: bitwise given
//! the draws. Peak memory: one grid, `3 D H W` float32.

use super::super::super::super::core::error::Result;
use super::super::super::super::kernels::interp::grid_sample::{Padding, grid_sample_3d};
use super::super::super::super::kernels::math::axis::linspace_f32;
use super::super::super::C32;
use super::super::super::gradwarp::{GradwarpResidual, ResidualSetup, exponents, residual_plan};
use super::super::super::kspace::table;
use super::super::plan::VolPlan;
use super::super::warp::steps_moves;
use super::super::{Vol, VolRun};
use super::ChemPlan;

impl VolRun for GradwarpResidual {
    fn plan(&self, v: &Vol) -> Result<Option<VolPlan>> {
        let [_, _, d, h, w] = v.shape;
        let p = residual_plan(self, v.ctx, [d, h, w], || Ok(v.geom.voxel_mm))?;
        Ok(p.map(|p| VolPlan::Chemistry(ChemPlan::Residual(p))))
    }
}

pub(super) fn run(p: &ResidualSetup, v: &Vol, x: &[C32], out: &mut [C32]) -> Result<()> {
    let [_, c, d, h, w] = v.shape;
    let terms = exponents();
    let id = [d, h, w].map(|n| (linspace_f32(-1.0, 1.0, n), steps_moves(n)));
    let n = c * d * h * w;
    for (s, (src, dst)) in x.chunks_exact(n).zip(out.chunks_exact_mut(n)).enumerate() {
        let cs = p.sample(s);
        let grid = table(d * h, 3 * w, v.threads, |r, row: &mut [f32]| {
            let (k, j) = (r / h, r % h);
            for (i, g) in row.as_chunks_mut::<3>().0.iter_mut().enumerate() {
                let at = [k, j, i];
                let flow = p.at(cs, &terms, std::array::from_fn(|a| p.axes[a][at[a]]));
                for (a, (line, (steps, moves))) in id.iter().enumerate() {
                    g[2 - a] = line[at[a]] + 2.0 * flow[a] / steps * moves;
                }
            }
        })?;
        grid_sample_3d(
            src,
            [1, c, d, h, w],
            &grid,
            [d, h, w],
            dst,
            Padding::Border,
            true,
            v.threads,
        )?;
    }
    Ok(())
}
