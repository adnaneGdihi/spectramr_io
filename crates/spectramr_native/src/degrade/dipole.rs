//! D17 `susceptibility` (`slice2d/fields.py::degrade_susceptibility`, family iv), image space:
//! per sample a `(H // 16 + 1) x (W // 16 + 1)` normal grid upsampled by torch's bicubic
//! ([`bicubic`], align_corners false) is the susceptibility `χ`; the field is
//! `ΔB0 = Re ifft2c(fft2c(χ) D)`, `D = k_b0² / |k|² - 1/3` on the centred grid (`-1/3` for
//! `slice_plane="axial"`, `D = 0` at DC), scaled to a peak of 1; the image is multiplied by
//! `exp(2πi θ ΔB0)` and by `clamp(exp(-8 θ max_dropout_pct ΔB0²), 0, 1)` (shared by the coils).
//! Draw `randn`, `(H // 16 + 1)(W // 16 + 1)` normals per sample (the owner's `per_sample_randn`
//! on the call's generator); natively the stream at that layout, so the field does not depend on
//! θ. No θ shortcut (the owner multiplies by ones at θ = 0).
//!
//! Equivalence given the owner's draws: the upsampling bitwise, the field's FFT pair `FFT_RTOL`,
//! the factors libm against SLEEF; `x` itself goes through no FFT, so a non-finite pixel stays
//! where it is. Peak memory: in place, plus one complex field and two factor planes per sample.

use super::super::core::error::{Error, Result};
use super::super::kernels::fft::Dir;
use super::super::kernels::interp::bicubic::bicubic;
use super::draws::{Kind, Src};
use super::kspace::{Mul, Per, centred_freqs, fft2c, scale};
use super::{Applied, C32, Ctx};

/// The real `H x W` dipole kernel of a slice.
fn dipole(h: usize, w: usize, along_y: bool, axial: bool) -> Vec<f32> {
    let (ky, kx) = (centred_freqs(h), centred_freqs(w));
    let third = (1.0f64 / 3.0) as f32;
    let mut d: Vec<f32> = (0..h * w)
        .map(|i| {
            if axial {
                return -third;
            }
            let (y, x) = (ky[i / w], kx[i % w]);
            let k2 = (x * x + y * y).max(1e-12);
            let a = if along_y { y } else { x };
            a * a / k2 - third
        })
        .collect();
    d[(h / 2) * w + w / 2] = 0.0;
    d
}

pub(super) fn susceptibility(ctx: &Ctx, buf: &mut [C32]) -> Result<Applied> {
    let drop_pct = ctx.opt("max_dropout_pct", 0.5)?;
    let [b, _, h, w] = ctx.shape;
    let (hl, wl) = (h / 16 + 1, w / 16 + 1);
    let z = Src::new(
        ctx.draws,
        ctx.stream,
        "randn",
        Kind::Normal,
        b,
        hl * wl,
        hl * wl,
        0,
    )?;
    let along_y = match ctx.opt_str("b0_axis", "y")? {
        "y" => true,
        "x" => false,
        a => {
            return Err(Error::Value(format!(
                "b0_axis must be 'x' or 'y' for 2-D, got {a:?}."
            )));
        }
    };
    let axial = match ctx.opt_str("slice_plane", "coronal")? {
        "axial" => true,
        "sagittal" | "coronal" => false,
        p => {
            return Err(Error::Value(format!(
                "slice_plane must be 'axial'/'sagittal'/'coronal', got {p:?}."
            )));
        }
    };
    let n = h * w;
    let mut chi = vec![0f32; b * n];
    for s in 0..b {
        bicubic(
            &z.sample(s)?,
            [1, hl, wl],
            [h, w],
            &mut chi[s * n..][..n],
            false,
            ctx.threads,
        )?;
    }
    let mut k: Vec<C32> = chi.iter().map(|&v| C32::new(v, 0.0)).collect();
    let shape = [b, 1, h, w];
    fft2c(&mut k, h, w, Dir::Forward, ctx.threads)?;
    let kernel = dipole(h, w, along_y, axial);
    scale(&mut k, shape, Mul::Real(&kernel), Per::Point, ctx.threads)?;
    fft2c(&mut k, h, w, Dir::Inverse, ctx.threads)?;
    let c_phase = (2.0 * std::f64::consts::PI * ctx.theta) as f32;
    let c_drop = (-8.0 * ctx.theta * drop_pct) as f32;
    let (mut ph, mut keep) = (Vec::with_capacity(b * n), Vec::with_capacity(b * n));
    for plane in k.chunks_exact(n) {
        let top = plane.iter().fold(0f32, |m, v| {
            if m.is_nan() || v.re.is_nan() {
                f32::NAN
            } else {
                m.max(v.re.abs())
            }
        });
        let top = if top.is_nan() { top } else { top.max(1e-8) };
        for v in plane {
            let db = v.re / top;
            let (sn, cs) = (c_phase * db).sin_cos();
            ph.push(C32::new(cs, sn));
            let e = (c_drop * (db * db)).exp();
            keep.push(if e.is_nan() { e } else { e.clamp(0.0, 1.0) });
        }
    }
    scale(buf, ctx.shape, Mul::Complex(&ph), Per::Point, ctx.threads)?;
    scale(buf, ctx.shape, Mul::Real(&keep), Per::Point, ctx.threads)?;
    Ok(Applied::Done)
}
