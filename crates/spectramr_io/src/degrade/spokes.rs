//! D5 `radial_undersamp` (`slice2d/sampling_vd_radial.py::degrade_radial_undersampling`):
//! golden-angle spokes laid on the Cartesian grid, a cell kept when one of the first `n` spokes
//! passes within half a pixel of it.
//!
//! The spoke cover is [`masks::spoke_cover`](crate::masks::spoke_cover::spoke_cover). With
//! `R = 1 + (R_max - 1) θ`, the spoke count is the first `n` whose coverage
//! reaches `f32(1 / R)`, plus one, and centred k-space is multiplied by `first < n`. `R <= 1`
//! returns the complexified `x` (the owner's `x`).
//!
//! Draw `rand`: one uniform per call (the owner's generator, seeded with the call's seed);
//! natively the call's stream, so the spoke order does not depend on θ and the kept set grows
//! as θ falls (nested). Equivalence given the owner's draw: the mask is bitwise (float64 `sin`/
//! `cos` are correctly rounded in both up to an ulp that moves a cell only at `d` within an ulp
//! of 0.5); the FFT pair `FFT_RTOL`. Cost `O(n (H + W))` for the `n` spokes the mask keeps;
//! peak memory one float32 per cell.

use super::super::core::error::Result;
use super::super::masks::spoke_cover::spoke_cover;
use super::draws::Kind;
use super::kplan::{Domain, Factors, KPlan};
use super::kspace::Per;
use super::{Applied, C32, Ctx};

super::op::numbers!(Complex Radial = "radial_undersamp" by radial { R_max = 8.0 });

pub(crate) fn radial_plan(o: &Radial, ctx: &Ctx) -> Result<KPlan<'static>> {
    let r_max = o.R_max;
    let u = ctx.draw("rand", Kind::Uniform, 1, 1)?;
    let r = 1.0 + (r_max - 1.0) * ctx.theta;
    if r.is_nan() || r <= 1.0 {
        return Ok(KPlan::Skip(Applied::Done));
    }
    let [_, _, h, w] = ctx.shape;
    let phi0 = f64::from(u.sample(0)?[0]) * std::f64::consts::TAU;
    let mask = spoke_cover(h, w, phi0, (1.0 / r) as f32);
    Ok(KPlan::Mul(Factors::Real(mask), Per::Point, Domain::Always))
}

super::op::host!(super::kplan::run; radial(Radial) = radial_plan);
