//! k-space line axes on 2-D slices (family ii), each one per-line multiplier between `fft2c` and
//! `ifft2c` ([`kspace::scale`]):
//!
//! - D8 `nyquist_ghost` (`slice2d/kspace_phase.py`): odd PE lines times `exp(i φ)`,
//!   `φ = f32(θ max_phase_rad)`, even lines times `1`. Deterministic. This is the EPI N/2 ghost,
//!   not torchio's `RandomGhosting`.
//! - D24 `partial_fourier` (`slice2d/sampling_cartesian.py`): the last
//!   `cut = round_half_even(n (1 - frac))` lines of `axis` zeroed (`ky`, default: PE rows,
//!   `n = H`; `kx`: readout columns, `n = W`), `frac = 1 - (1 - min_fraction) θ`, Python's slice
//!   `[n - cut:]` (a negative start counts from the end). Deterministic. Not the sampling mask of
//!   [`crate::masks::lines::partial_fourier`], which keeps the other half around a centre patch.
//! - D3 `cartesian_undersamp`: `undersample.rs`, on the same path.
//!
//! θ: the owners do not short-circuit, so at a multiplier of exactly one they return
//! `ifft2c(fft2c(x))`, `x` up to FFT rounding (and a non-finite value spread over its plane); here
//! that case returns `x` itself, complexified first as the owners do (so `|x|` for a real input). Equivalence otherwise: the line factors are the owners' float32
//! values (`cos`/`sin` libm here, SLEEF in torch), the FFT pair `FFT_RTOL`. Peak memory: in place,
//! plus one factor per line and the FFT's per-thread tiles.

use super::super::core::error::{Error, Result};
use super::super::core::names::{List, Names};
use super::super::masks::rules::{py_round, py_slice};
use super::kplan::{Domain, Factors, KPlan};
use super::kspace::{Per, cis};
use super::{Applied, C32, Ctx};

super::op::numbers!(Complex NyquistGhost = "nyquist_ghost" by nyquist_ghost {
    max_phase_rad = std::f64::consts::PI,
});
super::op::opts!(Complex PartialFourier = "partial_fourier" by partial_fourier {
    min_fraction: f64 = opt(0.625),
    axis: String = opt_str("ky"),
});

/// `true` for the readout axis.
const PF_AXES: Names<bool> = Names::pairs(
    &[("ky", false), ("kx", true)],
    "axis must be 'ky' or 'kx'; got '{name}'.",
    List::Plain,
);

super::op::host!(super::kplan::run;
    nyquist_ghost(NyquistGhost) = nyquist_ghost_plan,
    partial_fourier(PartialFourier) = partial_fourier_plan,
);

pub(crate) fn nyquist_ghost_plan(o: &NyquistGhost, ctx: &Ctx) -> Result<KPlan<'static>> {
    let phi = (ctx.theta * o.max_phase_rad) as f32;
    let odd = cis(phi);
    let m: Vec<C32> = (0..ctx.shape[2])
        .map(|ky| if ky % 2 == 1 { odd } else { C32::new(1.0, 0.0) })
        .collect();
    Ok(KPlan::Mul(
        Factors::Complex(m),
        Per::Line,
        Domain::UnlessOne,
    ))
}

/// `v` when finite, else the error Python's `int(v)` / `round(v)` raises.
pub(super) fn finite(v: f64) -> Result<f64> {
    if v.is_finite() {
        Ok(v)
    } else {
        Err(Error::Value(format!(
            "cannot convert float {} to integer",
            if v.is_nan() { "NaN" } else { "infinity" }
        )))
    }
}

pub(crate) fn partial_fourier_plan(o: &PartialFourier, ctx: &Ctx) -> Result<KPlan<'static>> {
    let readout = PF_AXES.parse(&o.axis)?;
    let frac = 1.0 - (1.0 - o.min_fraction) * ctx.theta;
    let (n, per) = if readout {
        (ctx.shape[3], Per::Column)
    } else {
        (ctx.shape[2], Per::Line)
    };
    let cut = py_round(finite(n as f64 * (1.0 - frac))?);
    let zeroed = if cut > 0 {
        py_slice(n as i64 - cut, n as i64, n)
    } else {
        n..n
    };
    let mut m = vec![1f32; n];
    m[zeroed].fill(0.0);
    Ok(KPlan::Mul(Factors::Real(m), per, Domain::UnlessOne))
}
