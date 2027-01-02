//! `gfactor_noise` and `pi_residual_aliasing` on a volume (`catalogue/recon_sense.py`): the 2-D
//! ops' setup, solve and sum (`degrade::sense`, `degrade::sense_pi`) on the `(D, H)` plane of
//! `(B, C, D H, W)`, aliased at `(R_slice, R_pe)` with the CAIPI shift
//! ([`AliasPlan::caipi`](crate::coils::alias::AliasPlan::caipi)), the seeded maps on `(z, y, x)`
//! and one 3-D smooth `eps` field per coil. Peak memory: the maps in float64 and one buffer of
//! the padded volume per sample.

use super::super::super::noise::normal_pair;
use super::super::super::sense::{self, GfactorNoise, Grid, Setup, gfactor_setup};
use super::super::super::sense_pi::{self, PiResidualAliasing, pi_setup};
use super::super::super::{C32, Ctx};
use super::super::fields::smooth_threads;
use super::super::noise::{Counters, counters, folded};
use super::super::plan::VolPlan;
use super::super::{Vol, VolRun};
use super::{ContrastPlan, wrap};
use crate::core::error::Result;

/// `gfactor_noise` past its checks: the maps and sets, and `f32(θ sigma_max)`.
pub(crate) struct GfactorPlan {
    pub setup: Setup,
    pub scale: f32,
    #[cfg_attr(not(feature = "cuda"), allow(dead_code))]
    pub draws: (Counters, Counters),
}

/// `pi_residual_aliasing` past its checks: the maps and sets, the `eps` uniforms (16 a coil) and
/// `f32(θ eps_max)`.
pub(crate) struct ResidualPlan {
    pub setup: Setup,
    pub eps: Vec<f32>,
    pub amp: f32,
}

fn grid(v: &Vol) -> Grid {
    let [_, _, d, h, w] = v.shape;
    Grid {
        dims: [d, h, w],
        voxel: v.geom.voxel_mm,
        slice: false,
    }
}

impl VolRun for GfactorNoise {
    fn plan(&self, v: &Vol) -> Result<Option<VolPlan>> {
        let ctx = folded(v);
        let Some((setup, scale)) = gfactor_setup(self, &ctx, &grid(v))? else {
            return Ok(None);
        };
        let (re, im) = normal_pair(&ctx, "re", "im")?;
        wrap(ContrastPlan::Gfactor(GfactorPlan {
            setup,
            scale,
            draws: (counters(&re), counters(&im)),
        }))
    }
}

impl VolRun for PiResidualAliasing {
    fn plan(&self, v: &Vol) -> Result<Option<VolPlan>> {
        let Some((setup, eps, amp)) = pi_setup(self, &folded(v), &grid(v))? else {
            return Ok(None);
        };
        wrap(ContrastPlan::Residual(ResidualPlan { setup, eps, amp }))
    }
}

pub(super) fn add_noise(p: &GfactorPlan, ctx: &Ctx, out: &mut [C32]) -> Result<()> {
    sense::add_gfactor_noise(&p.setup, p.scale, ctx, out).map(|_| ())
}

pub(super) fn add_residual(p: &ResidualPlan, v: &Vol, ctx: &Ctx, out: &mut [C32]) -> Result<()> {
    let [_, _, d, h, w] = v.shape;
    sense_pi::add_residual(&p.setup, (&p.eps, p.amp), ctx, out, |u| {
        smooth_threads(u, [u.len() / 16, d, h, w], v.threads)
    })
    .map(|_| ())
}
