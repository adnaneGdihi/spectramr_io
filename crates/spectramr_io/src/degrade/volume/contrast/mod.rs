//! The transmit, contrast and parallel-imaging axes on a volume (`catalogue/transmit.py`,
//! `transmit_prep.py`, `field_contrast.py`, `recon_sense.py`), each one 5-D function of the owner
//! that serves both modes: `b1_transmit`, `dielectric_b1`, `imperfect_fat_sat`,
//! `imperfect_inversion` and `field_contrast` here, `gfactor_noise` and `pi_residual_aliasing` in
//! [`sense`]. (`sar_limited_flip` weights the lines of each slice or kz partition alone: a
//! `per_slice` fold in both modes.)
//!
//! The signal laws, statistics and solvers are the 2-D ops' on `(B, C, D H, W)`, so a statistic is
//! taken over the whole volume as the owner takes it. What a volume adds is built here: the fields
//! on `(z, y, x)` and maps of rank up to 5 broadcast by torch's rule (a rank-4 map is `(C, D, H,
//! W)`). The first five run in the input's own dtype, so a real image keeps its sign; the noise
//! and the residual are complex (`|y|` of a real image).
//!
//! Peak memory: one `D H W` map per sample (two and `|x|` for the fat), the contrast's two
//! complex signal volumes per map, and what [`sense`] states.

pub(crate) mod sense;

use super::super::field_contrast::{self, FieldContrast, contrast_setup};
use super::super::grid::{field_axes_3d, mm_axis};
use super::super::inputs::aligned;
use super::super::op::OpSpec;
use super::super::sense::GfactorNoise;
use super::super::sense_pi::PiResidualAliasing;
use super::super::transmit::{
    B1Transmit, DielectricB1, apply_kappa, bright_kappa, calibrate_apply, given_kappa,
    standing_kappa,
};
use super::super::transmit_prep::{
    FatSatSetup, ImperfectFatSat, ImperfectInversion, InversionSetup, add_fat, add_recovery,
    fat_sat_setup, joint_extent,
};
use super::super::transmit_signal::Signal;
use super::super::{Data, DataMut};
use super::fields::{smooth_draws, smooth_threads};
use super::noise::folded;
use super::plan::VolPlan;
use super::{BOTH, NO_DETAIL, Vol, VolOp, VolRun, boxed};
use crate::core::error::{Error, Result};
use sense::{GfactorPlan, ResidualPlan};

/// What one of these axes runs.
pub(crate) enum ContrastPlan {
    /// θ = 0 of an axis in the input's own dtype: the input itself, a real one with its sign.
    Same,
    Transmit {
        signal: Signal,
        kappa: Kappa,
    },
    FatSat(FatSatSetup),
    Inversion(InversionSetup),
    Field(field_contrast::Setup),
    Gfactor(GfactorPlan),
    Residual(ResidualPlan),
}

/// A B1+ scale map.
pub(crate) enum Kappa {
    /// The `kappa_map` input at θ: one volume per batch, sample or coil.
    Given(Vec<f32>),
    /// `1 + peak s` of the centre-bright shape and a smooth field of `modes`, calibrated.
    Bright {
        modes: Vec<f32>,
        axes: [Vec<f32>; 3],
        peak: f32,
    },
    /// `1 + amp cos(2 pi |r| / lambda)`, calibrated.
    Standing {
        axes: [Vec<f32>; 3],
        amp: f32,
        lambda: f32,
    },
}

const QMAPS: &[&str] = &["qmaps.t1", "qmaps.t2", "qmaps.pd"];
const SENSE: &[&str] = &["coil_maps", "coil_covariance"];

pub(super) fn ops() -> [VolOp; 7] {
    [
        op!(B1Transmit, BOTH, &["rand"], &["kappa_map"], NO_DETAIL),
        op!(DielectricB1, BOTH, &[], &[], NO_DETAIL),
        op!(
            ImperfectFatSat,
            BOTH,
            &["rand", "fat"],
            &["fat_map", "b0_map_hz"],
            NO_DETAIL
        ),
        op!(ImperfectInversion, BOTH, &[], QMAPS, NO_DETAIL),
        op!(FieldContrast, BOTH, &[], QMAPS, NO_DETAIL),
        op!(GfactorNoise, BOTH, &["csm", "re", "im"], SENSE, NO_DETAIL),
        op!(PiResidualAliasing, BOTH, &["csm", "eps"], SENSE, NO_DETAIL),
    ]
}

impl ContrastPlan {
    /// Whether the axis runs in the input's own dtype (a real input is not lifted to complex).
    pub(crate) fn keeps_real(&self) -> bool {
        !matches!(self, Self::Gfactor(_) | Self::Residual(_))
    }
}

fn wrap(p: ContrastPlan) -> Result<Option<VolPlan>> {
    Ok(Some(VolPlan::Contrast(p)))
}

/// The batch and channel extents of the map input `name` under torch's broadcasting to the
/// call's shape; `None` when absent.
fn extent(v: &Vol, name: &str, axis: &str) -> Result<Option<[usize; 2]>> {
    let Some(a) = v.ctx.inputs.get(name) else {
        return Ok(None);
    };
    let [b, c, ..] = aligned(&a.shape, v.shape).ok_or_else(|| {
        Error::Value(format!(
            "{axis}: {name} of shape {:?} does not broadcast to the input {:?}",
            a.shape, v.shape
        ))
    })?;
    Ok(Some([b, c]))
}

/// The map input `name` at `(bm, cm, D, H, W)`, in float32.
fn map(v: &Vol, name: &str, axis: &str, (bm, cm): (usize, usize)) -> Result<Option<Vec<f32>>> {
    let [_, _, d, h, w] = v.shape;
    let a = v.ctx.inputs.get(name);
    a.map(|a| a.broadcast(axis, [bm, cm, d, h, w])).transpose()
}

impl VolRun for B1Transmit {
    fn plan(&self, v: &Vol) -> Result<Option<VolPlan>> {
        const AXIS: &str = "b1_transmit";
        let signal = self.signal()?;
        if v.theta <= 0.0 {
            return wrap(ContrastPlan::Same);
        }
        let [b, c, d, h, w] = v.shape;
        let kappa = match extent(v, "kappa_map", AXIS)? {
            // A plane per batch, sample or coil: a map over the coils alone is given per sample.
            Some([bm, cm]) => {
                let to = if cm > 1 { (b, c) } else { (bm, 1) };
                let mut k = map(v, "kappa_map", AXIS, to)?.unwrap_or_default();
                given_kappa(&mut k, v.theta as f32);
                Kappa::Given(k)
            }
            None => Kappa::Bright {
                modes: smooth_draws(v.ctx, b)?,
                axes: field_axes_3d([d, h, w], v.geom.voxel_mm),
                peak: self.kappa_peak as f32,
            },
        };
        wrap(ContrastPlan::Transmit { signal, kappa })
    }
}

impl VolRun for DielectricB1 {
    fn plan(&self, v: &Vol) -> Result<Option<VolPlan>> {
        let (signal, lambda) = self.checked()?;
        if v.theta <= 0.0 {
            return wrap(ContrastPlan::Same);
        }
        let voxel = v.geom.voxel_mm.unwrap_or([1.0; 3]);
        let kappa = Kappa::Standing {
            axes: [0, 1, 2].map(|k| mm_axis(v.shape[2 + k], voxel[k])),
            amp: self.standing_wave_amplitude as f32,
            lambda,
        };
        wrap(ContrastPlan::Transmit { signal, kappa })
    }
}

impl VolRun for ImperfectFatSat {
    fn plan(&self, v: &Vol) -> Result<Option<VolPlan>> {
        let full = (v.shape[0], v.shape[1]);
        let s = fat_sat_setup(self, v.ctx, |name| map(v, name, "imperfect_fat_sat", full))?;
        wrap(s.map_or(ContrastPlan::Same, ContrastPlan::FatSat))
    }
}

impl VolRun for ImperfectInversion {
    fn plan(&self, v: &Vol) -> Result<Option<VolPlan>> {
        const AXIS: &str = "imperfect_inversion";
        let (Some(t1), Some(pd)) = (extent(v, "qmaps.t1", AXIS)?, extent(v, "qmaps.pd", AXIS)?)
        else {
            return Err(ImperfectInversion::no_maps());
        };
        let ti = self.ti()?;
        if v.theta <= 0.0 {
            return wrap(ContrastPlan::Same);
        }
        let to = joint_extent([t1, pd], (v.shape[0], v.shape[1]));
        let get = |name| map(v, name, AXIS, to).map(Option::unwrap_or_default);
        wrap(ContrastPlan::Inversion(InversionSetup {
            bm: to.0,
            cm: to.1,
            t1: get("qmaps.t1")?,
            pd: get("qmaps.pd")?,
            gain: self.gain(v.theta),
            neg_ti: -ti as f32,
        }))
    }
}

impl VolRun for FieldContrast {
    fn plan(&self, v: &Vol) -> Result<Option<VolPlan>> {
        let s = contrast_setup(self, &folded(v), &v.shape[2..])?;
        wrap(s.map_or(ContrastPlan::Same, ContrastPlan::Field))
    }
}

/// `p` on the host, in the input's dtype when it [`keeps_real`](ContrastPlan::keeps_real).
pub(super) fn run_host(p: &ContrastPlan, v: &Vol, x: Data, mut out: DataMut) -> Result<()> {
    let ctx = &folded(v);
    let t = v.threads;
    let [_, _, d, h, w] = v.shape;
    if let ContrastPlan::Transmit { signal, kappa } = p {
        let full = match kappa {
            Kappa::Given(k) => return apply_kappa(ctx, signal, k, x, out),
            Kappa::Bright { modes, axes, peak } => {
                let rand = smooth_threads(modes, [v.shape[0], d, h, w], t)?;
                bright_kappa(axes.each_ref().map(Vec::as_slice), &rand, *peak, t)?
            }
            &Kappa::Standing {
                ref axes,
                amp,
                lambda,
            } => standing_kappa(axes.each_ref().map(Vec::as_slice), amp, lambda, t)?,
        };
        return calibrate_apply(ctx, signal, &full, x, out);
    }
    match (x, &mut out) {
        (Data::Complex(x), DataMut::Complex(o)) => o.copy_from_slice(x),
        (Data::Real(x), DataMut::Real(o)) => o.copy_from_slice(x),
        _ => unreachable!("dtypes checked by apply_volume"),
    }
    match (p, out) {
        (ContrastPlan::Same | ContrastPlan::Transmit { .. }, _) => Ok(()),
        (ContrastPlan::FatSat(s), out) => add_fat(s, ctx, out, |u| {
            smooth_threads(u, [u.len() / 16, d, h, w], t)
        }),
        (ContrastPlan::Inversion(s), out) => add_recovery(s, ctx, out),
        (ContrastPlan::Field(s), out) => field_contrast::reweight(s, ctx, h, out),
        (ContrastPlan::Gfactor(g), DataMut::Complex(o)) => sense::add_noise(g, ctx, o),
        (ContrastPlan::Residual(r), DataMut::Complex(o)) => sense::add_residual(r, v, ctx, o),
        (ContrastPlan::Gfactor(_) | ContrastPlan::Residual(_), DataMut::Real(_)) => {
            unreachable!("a real input of a complex axis is lifted by apply_volume")
        }
    }
}
