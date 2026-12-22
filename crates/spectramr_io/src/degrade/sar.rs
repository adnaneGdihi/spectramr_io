//! D55 `sar_limited_flip` (`catalogue/transmit_sar.py`, family vii): each phase-encode line of a
//! slice is scaled by `A_n(α) / A_n(180)`, `A_n` the EPG echo magnitude of the line's echo `n`
//! ([`kernels::epg`], 90 degree excitation, unit `rho` and `b1`, float32 `t1_ms`, `t2_ms`), `α =
//! 180 - θ max_reduction_deg`, between `fft2c` and `ifft2c` ([`through_kspace`], [`Per::Line`]).
//! Line `ky` falls in group `g = ky etl // H` (`shot_index` of `ky TR`, which is `ky` on a slice:
//! [`line_rank`]); its echo is `(g - g(H // 2) + c - 1) mod etl`, `c` the centre echo,
//! `echo_index(te_ms, esp_ms, etl)` or `max(1, etl // 2)` without a TE.
//!
//! Options are checked before the θ = 0 shortcut (θ = 0 returns `x`), as the owner. No draws.
//! `voxel_mm` is required and unread, as the owner's `VoxelSliceKernel`. Equivalence: the weights
//! within the EPG kernel's bound (libm against SLEEF), then the FFT pair, `FFT_RTOL`. Peak memory:
//! in place, plus `H` weights and `2 etl` echoes.

use super::super::core::error::{Error, Result};
use super::super::kernels::alloc::{reserve, try_vec};
use super::super::kernels::epg::{Epg, FseTrain};
use super::inputs::voxel_mm_or_none;
use super::kplan::{Domain, Factors, KPlan};
use super::kspace::Per;
use super::op_read::retired_repr;
use super::timing::line_rank;
use super::{Applied, C32, Ctx};

super::op::opts!(Complex SarLimitedFlip = "sar_limited_flip" by sar_limited_flip {
    etl: std::result::Result<i64, super::super::core::meta::Meta> = opt_int(16),
    esp_ms: (f64, String) = opt_shown(10.0),
    te_ms: (Option<f64>, String) = opt_nullable_shown(),
    t1_ms: (f64, String) = opt_shown(1000.0),
    t2_ms: (f64, String) = opt_shown(80.0),
    max_reduction_deg: f64 = opt(120.0),
});

/// `tse_forward.echo_index`: the 1-based echo nearest `te_ms`, `round` half to even.
fn echo_index(o: &SarLimitedFlip, te: f64, esp: f64, etl: usize) -> Result<usize> {
    let r = (te / esp).round_ties_even();
    if r.is_nan() {
        return Err(Error::Value("cannot convert float NaN to integer".into()));
    }
    if r.is_infinite() {
        return Err(Error::Value(
            "cannot convert float infinity to integer".into(),
        ));
    }
    if r < 1.0 || r > etl as f64 {
        // Python's int of the rounded value: `-0.0` is `0`, a huge one keeps its digits.
        let k = if r.abs() < 1e18 {
            format!("{}", r as i64)
        } else {
            format!("{r:.0}")
        };
        return Err(Error::Value(format!(
            "TE={} ms with echo spacing {} ms puts the echo at {k}, outside 1..{etl}",
            o.te_ms.1, o.esp_ms.1
        )));
    }
    Ok(r as usize)
}

/// `[etl]` echo magnitudes of the 90-degree-excited train at `refocus` degrees.
fn amplitudes(refocus: f64, etl: usize, esp: f64, t1: f32, t2: f32) -> Result<Vec<f32>> {
    let mut a = try_vec(etl, 0f32, "sar_limited_flip", "etl")?;
    reserve(
        etl.saturating_add(1),
        3 * size_of::<f64>(),
        "sar_limited_flip",
        "etl",
    )?;
    Epg::new(FseTrain::new(90.0, refocus, etl, esp))?.echoes(1.0, t1, t2, 1.0, &mut a);
    a.iter_mut().for_each(|v| *v = v.abs());
    Ok(a)
}

super::op::host!(super::kplan::run; sar_limited_flip(SarLimitedFlip) = sar_limited_flip_plan);

pub(crate) fn sar_limited_flip_plan(o: &SarLimitedFlip, ctx: &Ctx) -> Result<KPlan<'static>> {
    voxel_mm_or_none(ctx, "sar_limited_flip")?;
    let etl = match &o.etl {
        Ok(n) if *n >= 1 => *n as usize,
        bad => {
            let shown = bad.as_ref().map_or_else(retired_repr, |n| n.to_string());
            return Err(Error::Value(format!(
                "etl must be a positive integer, got {shown}"
            )));
        }
    };
    let (esp, t1, t2) = (o.esp_ms.0, o.t1_ms.0, o.t2_ms.0);
    if !(esp > 0.0 && t1 > 0.0 && t2 > 0.0) {
        return Err(Error::Value(format!(
            "esp_ms, t1_ms and t2_ms must be positive, got {}, {}, {}",
            o.esp_ms.1, o.t1_ms.1, o.t2_ms.1
        )));
    }
    let centre = match o.te_ms.0 {
        None => (etl / 2).max(1),
        Some(te) => echo_index(o, te, esp, etl)?,
    };
    let reduction = o.max_reduction_deg;
    if ctx.theta <= 0.0 {
        return Ok(KPlan::Skip(Applied::Identity));
    }
    let (t1, t2) = (t1 as f32, t2 as f32);
    let ideal = amplitudes(180.0, etl, esp, t1, t2)?;
    let w: Vec<f32> = amplitudes(180.0 - reduction * ctx.theta, etl, esp, t1, t2)?
        .iter()
        .zip(&ideal)
        .map(|(a, b)| a / b)
        .collect();
    let h = ctx.shape[2];
    let group: Vec<usize> = line_rank(h, false).iter().map(|&r| r * etl / h).collect();
    let shift = (centre - 1 + etl) as isize - group[h / 2] as isize;
    let line: Vec<f32> = group
        .iter()
        .map(|&g| w[(g as isize + shift).rem_euclid(etl as isize) as usize])
        .collect();
    Ok(KPlan::Mul(Factors::Real(line), Per::Line, Domain::Always))
}
