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
//! where it is. The factor rows are built in parallel and applied in one pass. Peak memory: in
//! place, plus one complex field and one `(phase, dropout)` factor plane per sample.

use super::super::core::error::{Error, Result};
use super::super::core::scoped_par::try_for_each_run;
use super::super::kernels::interp::bicubic::bicubic;
use super::super::kernels::math::elementwise::mul_real;
use super::super::kernels::select::peak_abs;
use super::draws::Kind;
use super::kspace::{Mul, Per, centred_freqs, grid, through_kspace};
use super::{Applied, C32, Ctx};

super::op::opts!(Complex Susceptibility = "susceptibility" by susceptibility {
    max_dropout_pct: f64 = opt(0.5),
    b0_axis: String = opt_str("y"),
    slice_plane: String = opt_str("coronal"),
});

/// The real `H x W` dipole kernel of a slice.
pub(crate) fn dipole(h: usize, w: usize, along_y: bool, axial: bool) -> Vec<f32> {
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

/// D17 past its checks: the low-resolution normals (`(H // 16 + 1) (W // 16 + 1)` per sample),
/// the dipole kernel's `along_y`, `axial`, and the phase and dropout constants.
pub(crate) struct SusSetup<'a> {
    pub z: super::draws::Src<'a>,
    pub low: (usize, usize),
    pub along_y: bool,
    pub axial: bool,
    pub c_phase: f32,
    pub c_drop: f32,
}

pub(crate) fn susceptibility_setup<'a>(o: &Susceptibility, ctx: &Ctx<'a>) -> Result<SusSetup<'a>> {
    let drop_pct = o.max_dropout_pct;
    let [b, _, h, w] = ctx.shape;
    let (hl, wl) = (h / 16 + 1, w / 16 + 1);
    let z = ctx.draw("randn", Kind::Normal, b, hl * wl)?;
    let along_y = match o.b0_axis.as_str() {
        "y" => true,
        "x" => false,
        a => {
            return Err(Error::Value(format!(
                "b0_axis must be 'x' or 'y' for 2-D, got {a:?}."
            )));
        }
    };
    let axial = match o.slice_plane.as_str() {
        "axial" => true,
        "sagittal" | "coronal" => false,
        p => {
            return Err(Error::Value(format!(
                "slice_plane must be 'axial'/'sagittal'/'coronal', got {p:?}."
            )));
        }
    };
    Ok(SusSetup {
        z,
        low: (hl, wl),
        along_y,
        axial,
        c_phase: (2.0 * std::f64::consts::PI * ctx.theta) as f32,
        c_drop: (-8.0 * ctx.theta * drop_pct) as f32,
    })
}

fn susceptibility(o: &Susceptibility, ctx: &Ctx, buf: &mut [C32]) -> Result<Applied> {
    let SusSetup {
        z,
        low: (hl, wl),
        along_y,
        axial,
        c_phase,
        c_drop,
    } = susceptibility_setup(o, ctx)?;
    let [b, _, h, w] = ctx.shape;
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
    let kernel = dipole(h, w, along_y, axial);
    let field = Ctx {
        shape: [b, 1, h, w],
        ..*ctx
    };
    through_kspace(&field, &mut k, Mul::Real(&kernel), Per::Point)?;
    let tops: Vec<f32> = k
        .chunks_exact(n)
        .map(|plane| peak_abs(plane, |v| v.re, 1e-8))
        .collect();
    let fac = grid(b * h, w, ctx.threads, |l, x| {
        let db = k[l * w + x].re / tops[l / h];
        let (sn, cs) = (c_phase * db).sin_cos();
        let e = (c_drop * (db * db)).exp();
        (
            C32::new(cs, sn),
            if e.is_nan() { e } else { e.clamp(0.0, 1.0) },
        )
    })?;
    // One pass: the phase factor, then the dropout factor, as two multiplies (not their product).
    let c = ctx.shape[1];
    try_for_each_run(buf, w, ctx.threads, |first, run| -> Result<()> {
        for (j, row) in run.chunks_exact_mut(w).enumerate() {
            let r = first + j;
            let f = &fac[(r / (c * h)) * n + (r % h) * w..][..w];
            for (z, &(p, keep)) in row.iter_mut().zip(f) {
                *z = mul_real(*z * p, keep);
            }
        }
        Ok(())
    })?;
    Ok(Applied::Computed)
}
