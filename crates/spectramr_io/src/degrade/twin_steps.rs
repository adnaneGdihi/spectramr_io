//! The twin's stages as plans ([`Step`]), so the host chain ([`super::twin`]) and the device
//! chain (`backend::cuda::degrade::twin`) apply one stage from one owner of its options, levels
//! and draws. A field stage (`b0`, `b0_distortion`, `b1`, `chemical_shift`,
//! `gradient_nonlinearity`, `magic_angle`) is a [`Field`]: its op's typed options, run by that
//! op's host or device body; `eddy_current` is the `eddy` op's k-space plan.

use super::super::core::error::Result;
use super::super::core::meta::Meta;
use super::draws::Kind;
use super::factor::{Window, run_window};
use super::interference::{self, SpikeNoise, Tones};
use super::kplan::{self, KPlan};
use super::noise::{self, ComplexGaussian};
use super::twin::{B1_ALPHA, CLEAN_DB};
use super::twin_levels::Levels;
use super::twin_side::TwinSide;
use super::twin_stage::Stage;
use super::{Applied, C32, Ctx, undersample, warp, windows};
use super::{chemical, field_maps, geometric, geowarp, level, magic, phase};

/// The stages planned here, every stage of the twin, in its order (the device twin's list).
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
pub(crate) const PLANNED: [Stage; 14] = [
    Stage::Motion,
    Stage::B0Distortion,
    Stage::GradientNonlinearity,
    Stage::MagicAngle,
    Stage::B1,
    Stage::B0,
    Stage::Gibbs,
    Stage::ChemicalShift,
    Stage::EddyCurrent,
    Stage::SpikeNoise,
    Stage::RfZipper,
    Stage::Noise,
    Stage::Undersampling,
    Stage::RfCrosstalk,
];

/// A field stage: the op it runs, with the options the twin's levels give it.
pub(crate) enum Field {
    B0Distortion(geometric::B0Geometric),
    GradientNonlinearity(geowarp::GradientNonlinearity),
    MagicAngle(magic::MagicAngle),
    /// `bias`'s field under the flip-angle gain at `f32(b1_strength θ scale)`.
    B1(f32),
    B0(field_maps::B0),
    ChemicalShift(chemical::ChemicalShift),
}

pub(crate) enum Step<'a> {
    Field(Field),
    /// `rigid_motion` with the rotation scale.
    Rigid(warp::RigidMotion, f64),
    Window(Window),
    Spike(SpikeNoise),
    /// `None`: no tone at a zero ratio.
    Tones(Option<Tones<'a>>),
    Noise(ComplexGaussian),
    K(KPlan<'a>),
    Skip,
}

/// Stage `stage`'s plan under its own context `sub`; `n_noise` is the call's noise normal count
/// (the undersampling permutation's sub-stream is `n_noise + 1`, as the twin draws it).
pub(crate) fn step<'a>(sub: &Ctx<'a>, lv: &Levels, stage: Stage, n_noise: u64) -> Result<Step<'a>> {
    Ok(match stage {
        Stage::Motion => {
            let s = lv.level("motion_severity")?.max(0.0);
            let px = lv.level("max_translation_mm")? / lv.voxel_mm()? * s;
            let o = warp::RigidMotion {
                max_translation: None,
                max_translation_px: px,
                max_rotation: None,
            };
            Step::Rigid(o, lv.level("max_rotation")? * s)
        }
        Stage::Gibbs if lv.level("gibbs_truncation")? < 1.0 => {
            let o = windows::Gibbs {
                min_truncation_radius: lv.level("gibbs_truncation")?,
                truncation_fraction: None,
            };
            Step::Window(windows::gibbs_window(&o, sub)?)
        }
        Stage::Gibbs => Step::Skip,
        Stage::SpikeNoise => Step::Spike(SpikeNoise {
            max_probability: lv.level("spike_probability")?,
            probability: None,
        }),
        Stage::RfZipper => Step::Tones(interference::zipper_plan(
            sub,
            lv.level("rf_zipper_location")?,
            lv.level("rf_zipper_intensity")?,
        )?),
        Stage::Noise => {
            let u = sub.draw("u", Kind::Uniform, 1, 1)?.sample(0)?[0];
            let (lo, hi) = lv.snr()?;
            let (lo, hi) = (lo as f32, hi as f32);
            let target = lo + u * (hi - lo);
            Step::Noise(ComplexGaussian {
                snr_max_db: CLEAN_DB,
                snr_min_db: f64::from(target),
            })
        }
        Stage::Undersampling => {
            let r = 1.0 + (lv.level("acceleration")? - 1.0) * sub.theta;
            if lv.level("acceleration")? > 1.0 && r > 1.0 {
                let cf = lv.level("center_fraction")?;
                Step::K(undersample::twin_plan(sub, r, cf, n_noise + 1)?)
            } else {
                Step::Skip
            }
        }
        Stage::RfCrosstalk => Step::Window(windows::rf_crosstalk_window(
            sub,
            lv.level("crosstalk_fraction")?,
        )?),
        Stage::EddyCurrent => {
            let o = phase::Eddy {
                linear_phase_scale: lv.level("eddy_strength")?,
                strength: None,
            };
            Step::K(phase::eddy_plan(&o, sub)?)
        }
        _ => Step::Field(field(sub, lv, stage)?),
    })
}

/// A field stage's op and options.
fn field(sub: &Ctx, lv: &Levels, stage: Stage) -> Result<Field> {
    Ok(match stage {
        Stage::B0Distortion => Field::B0Distortion(geometric::B0Geometric {
            max_b0_strength: lv.level("b0_strength")? * lv.field_scale()?,
            b0_strength: None,
            dwell_time: lv.dwell(sub.shape[3], lv.level("b0_dwell_time")?)?,
            sequence: lv.sequence()?,
        }),
        Stage::GradientNonlinearity => Field::GradientNonlinearity(geowarp::GradientNonlinearity {
            severity: None,
            max_severity: lv.level("gradient_nonlinearity_severity")?,
        }),
        Stage::MagicAngle => Field::MagicAngle(magic::MagicAngle {
            te: lv.level("magic_angle_te")?,
            t2_base: lv.level("magic_angle_t2_base")?,
            t2_magic: lv.level("magic_angle_t2_magic")?,
            collagen_fraction: lv.level("magic_angle_collagen_fraction")?,
            tissue_class: Some(Meta::Str(lv.tissue_class()?)),
        }),
        Stage::B1 => Field::B1((lv.level("b1_strength")? * sub.theta * lv.b1_scale()?) as f32),
        Stage::B0 => Field::B0(field_maps::B0 {
            strength: None,
            max_strength: lv.level("b0_strength")? * lv.field_scale()?,
        }),
        Stage::ChemicalShift => {
            let w = sub.shape[3] as f64;
            let own = lv.level("chemical_shift_hz")? * w * lv.level("b0_dwell_time")?;
            Field::ChemicalShift(chemical::ChemicalShift {
                max_shift_pixels: lv.chemical_px(own)?,
                shift_pixels: None,
                b0_T: None,
                bw_per_pixel_hz: None,
                sigma_cs_ppm: chemical::SIGMA_CS_PPM,
                fat_fraction: lv.fat_fraction()?.unwrap_or(chemical::FAT_FRACTION),
            })
        }
        s => unreachable!("{} is not a field stage", s.name()),
    })
}

/// The b1 gain's `(f32(α), f32(sin α))`.
pub(crate) fn b1_alpha() -> (f32, f32) {
    (B1_ALPHA as f32, B1_ALPHA.sin() as f32)
}

/// The b1 stage's gain at `s`: `sin(α clamp(1 + s cx cy, 0.3, 1.7)) / sin α`.
fn b1_gain(s: f32) -> impl Fn(f32, f32) -> f32 + Sync {
    let (alpha, den) = b1_alpha();
    move |cx, cy| (alpha * (1.0 + s * (cx * cy)).clamp(0.3, 1.7)).sin() / den
}

/// A resampling stage `f` on a copy of `buf`, written back into it.
fn gathered(
    sub: &Ctx,
    buf: &mut [C32],
    f: impl FnOnce(&Ctx, &[C32], &mut [C32]) -> Result<Applied>,
) -> Result<()> {
    let x = buf.to_vec();
    f(sub, &x, buf).map(|_| ())
}

fn run_field(sub: &Ctx, f: Field, buf: &mut [C32], side: &mut TwinSide) -> Result<()> {
    match f {
        Field::B0Distortion(o) => {
            side.b0_fired = side.want;
            let keep = side.want.then_some(&mut side.b0);
            gathered(sub, buf, |c, x, y| {
                geometric::b0_geometric_field(&o, c, x, y, keep)
            })
        }
        Field::GradientNonlinearity(o) => gathered(sub, buf, |c, x, y| {
            geowarp::gradient_nonlinearity(&o, c, x, y)
        }),
        Field::MagicAngle(o) => magic::magic_angle(&o, sub, buf).map(|_| ()),
        Field::B1(s) => level::bias_gain(sub, buf, "rand", b1_gain(s)).map(|_| ()),
        Field::B0(o) => field_maps::b0(&o, sub, buf).map(|_| ()),
        Field::ChemicalShift(o) => chemical::chemical_shift(&o, sub, buf).map(|_| ()),
    }
}

/// One stage's step on the host.
pub(crate) fn run_step(sub: &Ctx, step: Step, buf: &mut [C32], side: &mut TwinSide) -> Result<()> {
    match step {
        Step::Field(f) => run_field(sub, f, buf, side)?,
        Step::Rigid(o, scale) => _ = warp::rigid_scaled(&o, sub, buf, scale)?,
        Step::Window(w) => _ = run_window(sub, buf, w)?,
        Step::Spike(o) => _ = interference::spike_noise(&o, sub, buf)?,
        Step::Tones(Some(t)) => _ = interference::add_planned_tones(sub, buf, &t)?,
        Step::Noise(o) => _ = noise::complex_gaussian(&o, sub, buf)?,
        Step::K(p) => _ = kplan::run(sub, buf, p)?,
        Step::Tones(None) | Step::Skip => {}
    }
    Ok(())
}
