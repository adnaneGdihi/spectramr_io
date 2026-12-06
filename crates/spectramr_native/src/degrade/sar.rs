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
use super::super::kernels::epg::{Epg, FseTrain};
use super::inputs::voxel_mm_or_none;
use super::kspace::{Mul, Per, through_kspace};
use super::timing::line_rank;
use super::{Applied, C32, Ctx, Opt};

/// `tse_forward.echo_index`: the 1-based echo nearest `te_ms`, `round` half to even.
fn echo_index(ctx: &Ctx, te: f64, esp: f64, etl: usize) -> Result<usize> {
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
            ctx.shown("te_ms", te),
            ctx.shown("esp_ms", esp)
        )));
    }
    Ok(r as usize)
}

/// `[etl]` echo magnitudes of the 90-degree-excited train at `refocus` degrees.
fn amplitudes(refocus: f64, etl: usize, esp: f64, t1: f32, t2: f32) -> Result<Vec<f32>> {
    let mut a = vec![0f32; etl];
    Epg::new(FseTrain::new(90.0, refocus, etl, esp))?.echoes(1.0, t1, t2, 1.0, &mut a);
    a.iter_mut().for_each(|v| *v = v.abs());
    Ok(a)
}

pub(super) fn sar_limited_flip(ctx: &Ctx, buf: &mut [C32]) -> Result<Applied> {
    voxel_mm_or_none(ctx, "sar_limited_flip")?;
    let etl = match ctx.opt_int("etl", 16) {
        Ok(n) if n >= 1 => n as usize,
        bad => {
            let shown = bad.map_or_else(Opt::py_repr, |n| n.to_string());
            return Err(Error::Value(format!(
                "etl must be a positive integer, got {shown}"
            )));
        }
    };
    let (esp, t1, t2) = (
        ctx.opt("esp_ms", 10.0)?,
        ctx.opt("t1_ms", 1000.0)?,
        ctx.opt("t2_ms", 80.0)?,
    );
    if !(esp > 0.0 && t1 > 0.0 && t2 > 0.0) {
        return Err(Error::Value(format!(
            "esp_ms, t1_ms and t2_ms must be positive, got {}, {}, {}",
            ctx.shown("esp_ms", 10.0),
            ctx.shown("t1_ms", 1000.0),
            ctx.shown("t2_ms", 80.0)
        )));
    }
    let centre = match ctx.opt_nullable("te_ms")? {
        None => (etl / 2).max(1),
        Some(te) => echo_index(ctx, te, esp, etl)?,
    };
    let reduction = ctx.opt("max_reduction_deg", 120.0)?;
    if ctx.theta <= 0.0 {
        return Ok(Applied::Identity);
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
    through_kspace(ctx, buf, Mul::Real(&line), Per::Line)
}
