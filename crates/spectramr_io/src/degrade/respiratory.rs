//! D33 `respiratory_motion` (`catalogue/motion_respiratory.py::respiratory_motion_volume` through
//! `run_as_volume`, family iii) on a slice: line `ky`, acquired at [`line_times`], sees the
//! breathing state `u` ([`breathing_state`], origin `t0` one uniform per call); relative to
//! `u_ref` (the lines' mean, or 0 for `reference="exhale"`) the object is scaled along AP by
//! `1 + s (u - u_ref)` about the FFT centre and shifted along SI by `A (u - u_ref)` px, with
//! `s = θ peak_ap_scale`, `A = θ peak_si_mm / voxel_mm[si]` (the required `voxel_mm` input,
//! [`voxel_mm`]; `None` is the owner's unit voxel).
//!
//! The scaling is rendered on the quantised levels `round_half_even(u (n_states - 1))` actually
//! used, each by [`warp_slab`] (zeros padding) and gathered per line by [`pose_lines_by`] (a level
//! equal to `u_ref` is the image itself, as the owner's `_render`); the shift is the per-line
//! phase `exp(-2πi f d)` ([`ramp`]) with `d` rounded to float32 from float64, as `line_phase`.
//! `si_axis`/`ap_axis` take `pe` or `ro` (distinct; `slice` needs a volume and raises).
//!
//! Draw `t0`: one float64 uniform per call (`torch.rand(1, dtype=float64)` on the call's CPU
//! generator); natively variate 0 of the stream's float64 uniforms. It does not depend on θ, so
//! the line-to-level map does not either and the shift is linear in θ. θ <= 0 returns `x`.
//! Equivalence given `t0`: the warp is bitwise given the levels; `u` is float64 libm against
//! torch's vectorised `cos`/`sin`/`exp` (a level could differ only at an exact half), the mean is
//! summed in order; the phase and FFT pair `FFT_RTOL`. Peak memory: [`pose_lines_by`]'s, one
//! grid (built per rendered level) and one complex `H W` phase table.

use super::super::core::error::{Error, Result};
use super::super::core::names::{List, Names};
use super::draws::call_uniform_f64;
use super::inputs::voxel_mm;
use super::op_read::retired_repr;
use super::poses::{Poses, Render, Shift};
use super::timing::{Trace, breathing_state, line_times};
use super::{Applied, C32, Ctx};

const AXIS: &str = "respiratory_motion";

super::op::opts!(Complex RespiratoryMotion = "respiratory_motion" by respiratory {
    si_axis: Option<String> = opt_nullable_str(),
    ap_axis: Option<String> = opt_nullable_str(),
    peak_si_mm: f64 = opt(20.0),
    peak_ap_scale: f64 = opt(0.04),
    trace: String = opt_str("breathing"),
    reference: String = opt_str("mean"),
    period_s: f64 = opt(4.0),
    tr_s: f64 = opt(0.5),
    n_states: std::result::Result<i64, super::super::core::meta::Meta> = opt_int(16),
});

/// The axis names and their index in `(slice, pe, ro)`.
const AXES: Names<usize> = Names::pairs(
    &[("pe", 1), ("ro", 2), ("slice", 0)],
    "must be one of {legal}; got {name:?}",
    List::Brackets,
);

const REFERENCES: Names<bool> = Names::pairs(
    &[("exhale", true), ("mean", false)],
    "reference must be one of {legal}; got {name:?}",
    List::Brackets,
);

/// `resolve_axes`: the `(si, ap)` indices in `(slice, pe, ro)`, `default` where not given;
/// `volume`: the input has slices.
pub(crate) fn resolve_axes(
    o: &RespiratoryMotion,
    default: (&str, &str),
    volume: bool,
) -> Result<(usize, usize)> {
    let index = |key: &str, value: &str| match AXES.parse_after(&format!("{AXIS}: {key}"), value)? {
        0 if !volume => Err(Error::Value(format!(
            "{AXIS}: {key}='slice' needs a volume; a 2-D slice has none"
        ))),
        i => Ok(i),
    };
    let si_name = o.si_axis.as_deref().unwrap_or(default.0);
    let si = index("si_axis", si_name)?;
    let ap = index("ap_axis", o.ap_axis.as_deref().unwrap_or(default.1))?;
    if si == ap {
        return Err(Error::Value(format!(
            "{AXIS}: si_axis and ap_axis must be distinct; both {si_name:?}"
        )));
    }
    Ok((si, ap))
}

/// The checked breathing model.
pub(crate) struct Breathing {
    pub trace: Trace,
    exhale: bool,
    /// `n_states - 1`.
    top: f64,
}

impl Breathing {
    /// The state the object is registered to: the lines' mean, or end exhale.
    pub(crate) fn reference(&self, u: &[f64]) -> f64 {
        if self.exhale {
            0.0
        } else {
            u.iter().sum::<f64>() / u.len() as f64
        }
    }

    /// The pose of each line and every pose's quantised state from the reference.
    pub(crate) fn levels(&self, u: &[f64], u_ref: f64) -> (Vec<usize>, Vec<f64>) {
        let raw: Vec<usize> = u
            .iter()
            .map(|&v| (v * self.top).round_ties_even() as usize)
            .collect();
        let (lines, used) = super::poses::distinct(&raw);
        let level = |&p: &usize| p as f64 / self.top - u_ref;
        (lines, used.iter().map(level).collect())
    }
}

/// Breathing levels above this are not distinguishable in the float64 trace (native-only bound).
const MAX_STATES: i64 = 1 << 52;

/// The owner's checks of the options past the axes.
pub(crate) fn checks(o: &RespiratoryMotion) -> Result<Breathing> {
    let trace = Trace::parse(AXIS, &o.trace)?;
    let exhale = REFERENCES.parse_after(&format!("{AXIS}:"), &o.reference)?;
    let (si_mm, ap_scale) = (o.peak_si_mm, o.peak_ap_scale);
    let (period, tr) = (o.period_s, o.tr_s);
    let bad = |what: &str, v: f64| Err(Error::Value(format!("{AXIS}: {what}; got {v}")));
    if si_mm.is_nan() || si_mm < 0.0 {
        return bad("peak_si_mm must be >= 0", si_mm);
    }
    if !(0.0..1.0).contains(&ap_scale) {
        return bad("peak_ap_scale must be in [0, 1)", ap_scale);
    }
    if period.is_nan() || period <= 0.0 {
        return bad("period_s must be > 0", period);
    }
    if tr.is_nan() || tr <= 0.0 {
        return bad("tr_s must be > 0", tr);
    }
    let states = match o.n_states.clone() {
        Ok(n) if n > MAX_STATES => {
            return Err(Error::Value(format!(
                "{AXIS}: n_states must be <= {MAX_STATES} (a level finer than float64 resolves); \
                 got {n}"
            )));
        }
        Ok(n) if n >= 2 => n as f64,
        Ok(n) => {
            return Err(Error::Value(format!(
                "{AXIS}: n_states must be an int >= 2; got {n}"
            )));
        }
        Err(v) => {
            let got = retired_repr(&v);
            return Err(Error::Value(format!(
                "{AXIS}: n_states must be an int >= 2; got {got}"
            )));
        }
    };
    Ok(Breathing {
        trace,
        exhale,
        top: states - 1.0,
    })
}

pub(crate) fn respiratory_plan(o: &RespiratoryMotion, ctx: &Ctx) -> Result<Option<Poses>> {
    let (si, ap) = resolve_axes(o, ("pe", "ro"), false)?;
    let (si_pe, ap_pe) = (si == 1, ap == 1);
    let model = checks(o)?;
    let vox = voxel_mm(ctx, AXIS)?;
    if ctx.theta <= 0.0 {
        return Ok(None);
    }
    let h = ctx.shape[2];
    let t0 = call_uniform_f64(ctx.draws, ctx.stream, "t0", 0)?;
    let u = breathing_state(&line_times(h, o.tr_s), model.trace, o.period_s, t0);
    let u_ref = model.reference(&u);
    let shift_px = ctx.theta * o.peak_si_mm / vox[si];
    let s = ctx.theta * o.peak_ap_scale;
    let (lines, f) = if s > 0.0 {
        let (lines, levels) = model.levels(&u, u_ref);
        let factor = |&lv: &f64| (lv != 0.0).then_some((1.0 / (1.0 + s * lv) - 1.0) as f32);
        (Some(lines), levels.iter().map(factor).collect())
    } else {
        (None, Vec::new())
    };
    let shift = (shift_px > 0.0).then(|| {
        let d = u.iter().map(|&v| ((v - u_ref) * shift_px) as f32).collect();
        Shift { along_pe: si_pe, d }
    });
    Ok(Some(Poses {
        lines,
        render: Render::Scale { f, ap_pe },
        shift,
        // A shift along phase-encode is one factor per line, so the readout pair cancels.
        hybrid: si_pe,
    }))
}

super::op::host!(super::poses::run; respiratory(RespiratoryMotion) = respiratory_plan);
