//! D16 `chemical_shift` (`slice2d/fields.py::_delegate_chemical_shift` ->
//! `digital_twin/kspace_phase.py::simulate_chemical_shift`, scalar fat fraction; family iv): in
//! k-space the water part `k (1 - ff)` plus the fat part `(k e^{-2πi kx d}) ff` displaced by `d`
//! px along readout, `d = θ max_shift_pixels` (or `shift_pixels`), or `θ γ̄ B0 σ / BW` when both
//! `b0_T` and `bw_per_pixel_hz` are given (`chemical_shift_pixels`). The owner's option checks
//! and their order are kept. No draws. No θ shortcut (the owner's FFT pair runs at θ = 0). A
//! `fat_fraction_map` input (broadcast to the input, overriding `fat_fraction`) partitions in
//! image space: `x (1 - ff) + ifft2c(r fft2c(x ff))` (the owner's water FFT pair is linear, so
//! it is skipped; one complex copy more).
//!
//! Equivalence: the two parts are folded into one factor per `(ky, kx)` (`(1 - ff) + r ff`),
//! a rounding apart from the owner's sum of two products; the ramp `(cos, sin)` libm against
//! SLEEF; the FFT pair `FFT_RTOL`. Peak memory: in place plus one `H W` complex factor table.

use super::super::core::error::{Error, Result};
use super::super::kernels::math::elementwise::{add_alpha, mul_real};
use super::kspace::{Mul, Per, centred_freqs, cis, through_kspace};
use super::op_read::endpoint_override;
use super::{Applied, C32, Ctx};

/// `simulate_chemical_shift`'s default `fat_fraction`.
pub(super) const FAT_FRACTION: f64 = 0.15;

/// `simulate_chemical_shift`'s default `sigma_cs_ppm`.
pub(super) const SIGMA_CS_PPM: f64 = 3.5;

super::op::opts!(Complex ChemicalShift = "chemical_shift" by chemical_shift {
    max_shift_pixels: f64 = opt(14.0),
    shift_pixels: Option<f64> = opt_given(),
    b0_T: Option<f64> = opt_given(),
    bw_per_pixel_hz: Option<f64> = opt_given(),
    sigma_cs_ppm: f64 = opt(SIGMA_CS_PPM),
    fat_fraction: f64 = opt(FAT_FRACTION),
});

/// `kspace_phase.GAMMA_BAR_HZ_PER_T`, the one native copy.
pub(crate) const GAMMA_BAR: f64 = crate::kernels::GAMMA_MHZ_T * 1e6;

/// `kspace_phase.chemical_shift_pixels`: `γ̄ B0 σ / BW` px (Hz at `bw = 1`), in its float64 order.
pub(crate) fn chemical_shift_pixels(b0: f64, bw: f64, sigma_ppm: f64) -> f64 {
    GAMMA_BAR * b0 * (sigma_ppm * 1e-6) / bw
}

/// D16 past its checks: the readout ramp `cis(-2π kx d)` per column (`W`) and `f32(ff)`, `f32(1 - ff)`.
pub(crate) fn chemical_setup(o: &ChemicalShift, ctx: &Ctx) -> Result<(Vec<C32>, f32, f32)> {
    let (b0, bw) = (o.b0_T, o.bw_per_pixel_hz);
    if b0.is_some() != bw.is_some() {
        return Err(Error::Value(
            "chemical_shift needs both b0_T and bw_per_pixel_hz, or neither.".into(),
        ));
    }
    let (over, endpoint) = (
        ("shift_pixels", o.shift_pixels),
        ("max_shift_pixels", o.max_shift_pixels),
    );
    let (over, max) = endpoint_override("chemical_shift", over, endpoint, 14.0)?;
    if b0.is_some() && max != 14.0 {
        return Err(Error::Value(format!(
            "chemical_shift: max_shift_pixels={max:?} is ignored when b0_T and bw_per_pixel_hz \
             set the physical shift; pass one"
        )));
    }
    if over.is_some() && b0.is_some() {
        return Err(Error::Value(
            "chemical_shift takes shift_pixels or b0_T/bw_per_pixel_hz, not both.".into(),
        ));
    }
    let sigma = o.sigma_cs_ppm;
    let shift = match (b0, bw) {
        (Some(b0), Some(bw)) => {
            if bw <= 0.0 {
                return Err(Error::Value(format!(
                    "bw_per_pixel_hz must be > 0; got {bw:?}."
                )));
            }
            ctx.theta * chemical_shift_pixels(b0, bw, sigma)
        }
        _ => over.unwrap_or(ctx.theta * max),
    };
    let ff64 = o.fat_fraction;
    let kx = centred_freqs(ctx.shape[3]);
    let (cst, d) = ((-std::f64::consts::TAU) as f32, shift as f32);
    let ramp = kx.iter().map(|&k| cis(cst * k * d)).collect();
    Ok((ramp, ff64 as f32, (1.0 - ff64) as f32))
}

/// The scalar fat fraction's factor per column: `(1 - ff) + r ff`.
pub(crate) fn water_fat(ramp: &[C32], ff: f32, water: f32) -> Vec<C32> {
    ramp.iter()
        .map(|r| C32::new(water, 0.0) + *r * ff)
        .collect()
}

pub(super) fn chemical_shift(o: &ChemicalShift, ctx: &Ctx, buf: &mut [C32]) -> Result<Applied> {
    let (m, ff, water) = chemical_setup(o, ctx)?;
    if let Some(a) = ctx.inputs.get("fat_fraction_map") {
        let f = a.broadcast("chemical_shift", ctx.shape)?;
        let mut fat: Vec<C32> = buf.iter().zip(&f).map(|(z, &v)| mul_real(*z, v)).collect();
        buf.iter_mut()
            .zip(&f)
            .for_each(|(z, &v)| *z = mul_real(*z, 1.0 - v));
        through_kspace(ctx, &mut fat, Mul::Complex(&m), Per::Column)?;
        buf.iter_mut()
            .zip(&fat)
            .for_each(|(z, q)| *z = add_alpha(*z, *q));
        return Ok(Applied::Computed);
    }
    let m = water_fat(&m, ff, water);
    through_kspace(ctx, buf, Mul::Complex(&m), Per::Column).map(|_| Applied::Computed)
}
