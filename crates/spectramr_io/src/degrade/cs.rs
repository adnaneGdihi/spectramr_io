//! D66 `cs_recon_artifacts` (`catalogue/recon_cs.py`, family vii) on a slice: the image, edge-padded
//! to a multiple of `2^L` (`L = wavelet_levels`), is undersampled at `R = 1 + (r_max - 1) θ` on a
//! variable-density ky mask (`cartesian_mask_3d(1, H, R, density="variable")`: the centre band and
//! the weighted outer draw of `vd_cartesian`, [`undersample::centre_budget`],
//! [`undersample::weighted_outer`]) and reconstructed by `iterations` ISTA steps from the
//! zero-filled image: `x = ifft2c(M y + (1 - M) fft2c(x))`, then the Haar soft threshold
//! ([`kernels::haar`], the coarse band kept) at `λ = min(1, θ / lambda_ramp) lambda_max p99(|x|)`
//! per sample. The result is cropped back; every `(sample, coil)` plane is its own image.
//!
//! Draw `lines`: the owner's `multinomial` outer lines, one draw per call; natively the stream's
//! weighted order. θ <= 0 returns the complex input (the owner's `_ensure_complex(x)`; a real
//! image comes back as its magnitude).
//! The mask keeps whole ky lines, so the readout FFT pair cancels around the data-consistency
//! step: a finite plane runs it in the hybrid `(ky, x)` space on the phase-encode transform alone.
//! A plane holding a NaN or infinity takes the full 2-D transform, which spreads it over the plane
//! as the owner's `fft2c` does.
//! Equivalence: the FFT pairs (rustfft against pocketfft) feed back through the iterations; the
//! Haar steps and the threshold are the owner's float32 order. Peak memory: the padded planes,
//! complex, plus their measured k-space (`2 B C H' W'`) and one FFT scratch per thread.

use super::super::core::error::{Error, Result};
use super::super::core::meta::Meta;
use super::super::core::scoped_par;
use super::super::kernels::alloc;
use super::super::kernels::fft::{Conv, Dir, UnitPlan};
use super::super::kernels::haar;
use super::super::kernels::math::elementwise::{magnitude_threads, mul_real};
use super::super::kernels::math::pad::{PadMode, source_index};
use super::super::masks::band_lines::mark;
use super::kspace::abs;
use super::noise::signal_levels;
use super::op_read::retired_repr;
use super::undersample::{centre_budget, weighted_outer};
use super::{Applied, C32, Ctx};

const AXIS: &str = "cs_recon_artifacts";

super::op::opts!(Complex CsRecon = "cs_recon_artifacts" by cs_recon {
    r_max: f64 = opt(6.0),
    lambda_max: f64 = opt(0.01),
    lambda_ramp: f64 = opt(0.05),
    iterations: std::result::Result<i64, Meta> = opt_int(20),
    wavelet_levels: std::result::Result<i64, Meta> = opt_int(2),
    center_fraction: f64 = opt(0.08),
    alpha: (f64, String) = opt_shown(3.0),
});

/// The `h' x w'` edge-padded copy of an `h x w` plane.
fn padded(src: &[C32], h: usize, w: usize, hp: usize, wp: usize) -> Vec<C32> {
    let (ys, xs): (Vec<usize>, Vec<usize>) = (
        (0..hp)
            .map(|y| source_index(y as isize, h, PadMode::Edge) as usize)
            .collect(),
        (0..wp)
            .map(|x| source_index(x as isize, w, PadMode::Edge) as usize)
            .collect(),
    );
    ys.iter()
        .flat_map(|&y| xs.iter().map(move |&x| src[y * w + x]))
        .collect()
}

/// `complex_soft_threshold` of one coefficient.
pub(super) fn shrink(z: C32, t: f32) -> C32 {
    let mag = abs(z);
    mul_real(z, if mag > t { 1.0 - t / mag } else { 0.0 })
}

/// What a call runs, shared by the host and device bodies: the ISTA count, the Haar levels, the
/// padded plane, its ky mask and the threshold scale (`λ = scale p99(|x|)` per sample).
pub(crate) struct CsPlan {
    pub iterations: usize,
    pub levels: usize,
    pub hp: usize,
    pub wp: usize,
    pub mask: Vec<bool>,
    pub scale: f64,
}

/// The Haar level count, `[0, 16]`.
pub(crate) fn wavelet_levels(o: &CsRecon) -> Result<usize> {
    match o.wavelet_levels.clone() {
        Ok(n) if (0..=16).contains(&n) => Ok(n as usize),
        bad => {
            let shown = bad.map_or_else(|m| retired_repr(&m), |n| n.to_string());
            Err(Error::Value(format!(
                "{AXIS}: wavelet_levels must be an integer in [0, 16]; got {shown}"
            )))
        }
    }
}

/// The `h x w` plane edge-padded to a multiple of `2^levels` on each side.
pub(crate) fn haar_padded((h, w): (usize, usize), levels: usize) -> (usize, usize) {
    let step = 1usize << levels;
    (h.div_ceil(step) * step, w.div_ceil(step) * step)
}

/// `(iterations, levels)` after the option checks; `None` at θ <= 0.
pub(super) fn cs_checks(o: &CsRecon, theta: f64) -> Result<Option<(usize, usize)>> {
    let (r_max, lam_max) = (o.r_max, o.lambda_max);
    let (ramp, cf) = (o.lambda_ramp, o.center_fraction);
    let alpha = o.alpha.0;
    if !(r_max >= 1.0 && lam_max >= 0.0 && ramp > 0.0 && 0.0 < cf && cf <= 1.0) {
        return Err(Error::Value(format!(
            "{AXIS}: need r_max >= 1, lambda_max >= 0, lambda_ramp > 0, 0 < center_fraction <= 1"
        )));
    }
    let iterations = match o.iterations.clone() {
        Ok(n) if n >= 1 => n as usize,
        bad => {
            let shown = bad.map_or_else(|m| retired_repr(&m), |n| n.to_string());
            return Err(Error::Value(format!(
                "{AXIS}: iterations must be an integer >= 1; got {shown}"
            )));
        }
    };
    let levels = wavelet_levels(o)?;
    if theta <= 0.0 {
        return Ok(None);
    }
    if alpha.is_nan() || alpha < 0.0 {
        return Err(Error::Value(format!(
            "alpha must be >= 0, got {}",
            o.alpha.1
        )));
    }
    Ok(Some((iterations, levels)))
}

/// The options checked and the mask drawn, as the host runs them; `None` returns the complex
/// input unchanged (θ <= 0 or an empty batch).
pub(crate) fn cs_plan(o: &CsRecon, ctx: &Ctx, empty: bool) -> Result<Option<CsPlan>> {
    // `Done`, not `Identity`: the owner returns `_ensure_complex(x)`, a real image's magnitude.
    let Some((iterations, levels)) = cs_checks(o, ctx.theta)? else {
        return Ok(None);
    };
    if empty {
        return Ok(None);
    }
    let (r_max, lam_max) = (o.r_max, o.lambda_max);
    let (ramp, cf) = (o.lambda_ramp, o.center_fraction);
    let alpha = o.alpha.0;
    let [_, _, h, w] = ctx.shape;
    let (hp, wp) = haar_padded((h, w), levels);
    let r = 1.0 + (r_max - 1.0) * ctx.theta;
    let (band, n_outer) = centre_budget(hp, r, cf)?;
    let outer = weighted_outer(ctx, hp, &band, n_outer, alpha)?;
    // Each plane runs on two padded `hp x wp` copies.
    alloc::reserve(
        alloc::elems(&[hp, wp], AXIS, "wavelet_levels")?,
        16,
        AXIS,
        "wavelet_levels",
    )?;
    let mut mask = alloc::try_vec(hp, false, AXIS, "wavelet_levels")?;
    mark(&mut mask, band, &outer, true);
    let scale = (ctx.theta / ramp).min(1.0) * lam_max;
    Ok(Some(CsPlan {
        iterations,
        levels,
        hp,
        wp,
        mask,
        scale,
    }))
}

fn cs_recon(o: &CsRecon, ctx: &Ctx, buf: &mut [C32]) -> Result<Applied> {
    let Some(CsPlan {
        iterations,
        levels,
        hp,
        wp,
        mask,
        scale,
    }) = cs_plan(o, ctx, buf.is_empty())?
    else {
        return Ok(Applied::Done);
    };
    let [_, c, h, w] = ctx.shape;
    let n = h * w;
    let mut mags = vec![0f32; buf.len()];
    magnitude_threads(buf, &mut mags, ctx.threads)?;
    let lam: Vec<f32> = signal_levels(ctx, &mags)?
        .iter()
        .map(|&l| scale as f32 * l)
        .collect();
    drop(mags);
    let plans = |axes: &[usize]| {
        (
            UnitPlan::<f32>::new(&[hp, wp], axes, Dir::Forward, Conv::Centred),
            UnitPlan::<f32>::new(&[hp, wp], axes, Dir::Inverse, Conv::Centred),
        )
    };
    let (hybrid, full) = (plans(&[0]), plans(&[0, 1]));
    let (hl, wl) = (hp >> levels, wp >> levels);
    let t = scoped_par::threads_for(size_of_val(buf) * 4, ctx.threads);
    scoped_par::try_for_each_run(buf, n, t, |first, run| -> Result<()> {
        let (mut sf, mut si) = (hybrid.0.scratch(), hybrid.1.scratch());
        let (mut ff, mut fi) = (full.0.scratch(), full.1.scratch());
        for (k, plane) in run.chunks_exact_mut(n).enumerate() {
            let thr = lam[(first + k) / c];
            let finite = plane.iter().all(|z| z.re.is_finite() && z.im.is_finite());
            let ((fwd, inv), sf, si) = if finite {
                (&hybrid, &mut sf, &mut si)
            } else {
                (&full, &mut ff, &mut fi)
            };
            let mut y = padded(plane, h, w, hp, wp);
            fwd.run(None, &mut y, sf);
            // torch's `k * mask`: the complex multiply by `(m, 0)`, kept lines included.
            for (row, &m) in y.chunks_exact_mut(wp).zip(&mask) {
                let f = f32::from(u8::from(m));
                row.iter_mut().for_each(|z| *z = mul_real(*z, f));
            }
            let mut x = y.clone();
            inv.run(None, &mut x, si);
            for _ in 0..iterations {
                fwd.run(None, &mut x, sf);
                for ((row, src), &m) in x.chunks_exact_mut(wp).zip(y.chunks_exact(wp)).zip(&mask) {
                    if m {
                        row.copy_from_slice(src);
                    }
                }
                inv.run(None, &mut x, si);
                haar::plane(&mut x, hp, wp, levels, false);
                for (i, z) in x.iter_mut().enumerate() {
                    if i / wp >= hl || i % wp >= wl {
                        *z = shrink(*z, thr);
                    }
                }
                haar::plane(&mut x, hp, wp, levels, true);
            }
            for (row, src) in plane.chunks_exact_mut(w).zip(x.chunks_exact(wp)) {
                row.copy_from_slice(&src[..w]);
            }
        }
        Ok(())
    })?;
    Ok(Applied::Computed)
}
