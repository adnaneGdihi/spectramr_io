//! Option specs of the volume ops: names, defaults and the owner's checks at bind time.

use super::super::super::core::refusal::Refusal;
use super::super::op::{Args, OpSpec, Refused, Spec, spec};
use super::{crosstalk, history, inflow, profile, pve, slice_shift};

impl OpSpec for pve::ThroughPlanePve {
    const SPEC: Spec = spec!("through_plane_pve", []);
    fn read(_: &Args<'_>) -> Refused<Self> {
        Ok(Self)
    }
}

impl OpSpec for crosstalk::SliceCrosstalk {
    const SPEC: Spec = spec!(
        "slice_crosstalk",
        ["tr_ms", "t1_ms", "max_sigma_per_thickness"]
    );
    fn read(a: &Args<'_>) -> Refused<Self> {
        Ok(Self {
            tr_ms: positive_opt(a, "tr_ms", crosstalk::DEFAULT_TR_MS)?,
            t1_ms: positive_opt(a, "t1_ms", crosstalk::DEFAULT_T1_MS)?,
            max_sigma_per_thickness: a.opt("max_sigma_per_thickness", crosstalk::DEFAULT_SIGMA)?,
        })
    }
}

/// An option the owner checks `positive` (before its θ = 0 shortcut).
fn positive_opt(a: &Args<'_>, k: &'static str, default: f64) -> Refused<f64> {
    let (v, shown) = a.opt_shown(k, default)?;
    profile::positive(crosstalk::NAME, k, v, &shown).map_err(Refusal::of_error)
}

impl OpSpec for slice_shift::SliceShift {
    const SPEC: Spec = spec!(
        "off_resonance_slice_shift",
        [
            "bw_rf_hz",
            "peak_hz",
            "field_scale",
            "gradient_max_mT_per_m",
            "profile_field_scale"
        ]
    );
    fn read(a: &Args<'_>) -> Refused<Self> {
        let given = |k: &'static str| -> Refused<Option<(f64, String)>> {
            let (v, s) = a.opt_nullable_shown(k)?;
            Ok(v.map(|v| (v, s)))
        };
        Ok(Self {
            bw_rf_hz: a.opt_shown("bw_rf_hz", slice_shift::DEFAULT_BW_RF_HZ)?,
            peak_hz: given("peak_hz")?,
            field_scale: given("field_scale")?,
            gradient_max: given("gradient_max_mT_per_m")?,
            profile_field_scale: given("profile_field_scale")?,
        })
    }
}

impl OpSpec for inflow::InflowEnhancement {
    const SPEC: Spec = spec!(
        "inflow_enhancement",
        ["tr_ms", "t1_ms", "fa_deg", "max_velocity_cm_s"]
    );
    fn read(a: &Args<'_>) -> Refused<Self> {
        Ok(Self {
            tr_ms: a.opt_with_raw("tr_ms", 30.0)?,
            t1_ms: a.opt_with_raw("t1_ms", 1500.0)?,
            fa_deg: a.opt_with_raw("fa_deg", 30.0)?,
            max_velocity_cm_s: a.opt("max_velocity_cm_s", inflow::MAX_CM_S)?,
        })
    }
}

impl OpSpec for history::SpinHistory {
    const SPEC: Spec = spec!("spin_history", ["fa_deg", "tr_ms", "t1_ms", "peak_dz_mm"]);
    fn read(a: &Args<'_>) -> Refused<Self> {
        Ok(Self {
            fa_deg: a.opt_shown("fa_deg", 30.0)?,
            tr_ms: a.opt_shown("tr_ms", 50.0)?,
            t1_ms: a.opt_shown("t1_ms", 1000.0)?,
            peak_dz_mm: a.opt("peak_dz_mm", 5.0)?,
        })
    }
}
