//! k-space windows on 2-D slices (family ii), each one real factor per `(ky, kx)` point between
//! `fft2c` and `ifft2c` ([`kspace::scale`] with [`Per::Point`]):
//!
//! - D9 `gibbs` (`slice2d/sampling_cartesian.py::_delegate_gibbs` →
//!   `digital_twin/kspace_phase.py::simulate_gibbs_ringing`): keep `r <= t`,
//!   `r = sqrt(kx^2 + ky^2) / sqrt 2` on the `2 centred_freqs` grid, `t = 1 - θ (1 - min_r)` or the
//!   `truncation_fraction` override (not with a changed `min_truncation_radius`).
//! - D67 `recon_apodization` (`catalogue/recon_kspace.py`): `1 - θ s (1 - w_y w_x)`, `w` the
//!   hamming / hann / fermi window of `rho = |2 f|`.
//! - D68 `zero_fill_interp` (same file): keep the central `max(1, round(n (1 - θ f)))` samples of
//!   each axis (DC at `n // 2`).
//! - D12 `t2star_blur` (`slice2d/blur.py`): readout factor `exp(-r |f|)` (spin) or `exp(-r f)`
//!   (gradient), `r = θ max_readout_over_t2`; `r <= 0` returns `x` untouched, as the owner does.
//! - D13 `slice_pve` (same file): readout factor `exp(f32(-2 π^2 σ^2) f^2)`, `σ = θ max_kernel_px /
//!   4` px; `σ < 1e-3` returns `x`, as the owner does.
//! - D28 `resolution_snr` (same file): Gaussian window `exp(-2 π^2 σ^2 (fy^2 + fx^2))`,
//!   `σ = θ fwhm_max_px / 2.35482` (when above 1e-6 px), then complex k-space noise of std
//!   `θ rms / 10^(snr_floor/20) / sqrt 2`, `rms` the sample's clean k-space RMS. Draws: `re`, `im`,
//!   the owner's `per_sample_normal_pair` layout; nested in θ (one field, scaled by θ).
//!
//! - D49 `antialias_rolloff` (`catalogue/receive_noise.py`): optional k-space noise of std
//!   `noise_sigma rms` (`complex_white`: the pair times `sqrt(0.5)`, independent of θ), then the
//!   image times the readout Butterworth gain `1 / sqrt(1 + (|2 f| θ max_inverse_cutoff)^8)`; no
//!   FFT when `noise_sigma = 0`. Draws `re`, `im` as D28.
//!
//! The factors are the owners' float32 expressions (`cos`, `exp`, `sqrt` libm here, SLEEF in
//! torch). Where every factor is one (θ = 0, a full window) the owners round through the FFT pair
//! and this returns the complexified `x`. Equivalence otherwise `FFT_RTOL`. Peak memory: in place,
//! plus one float32 factor per `(ky, kx)` and the FFT's per-thread tiles.

use super::super::core::error::{Error, Result};
use super::super::kernels::fft::Dir;
use super::super::masks::rules::py_round;
use super::factor::{Window, run_window};
use super::grid::unit_axis;
use super::kscale::scale_from;
use super::kspace::{Mul, Per, Steps, centred_freqs, fft2c, grid, planes, scale, scale_plane};
use super::lines::finite;
use super::noise::{add_noise_at, normal_pair, sample_rms};
use super::op_read::endpoint_override;
use super::{Applied, C32, Ctx};

super::op::opts!(Complex T2star = "t2star_blur" by t2star {
    max_readout_over_t2: f64 = opt(4.0),
    echo: String = opt_str("spin"),
});
super::op::numbers!(Complex SlicePve = "slice_pve" by slice_pve { max_kernel_px = 20.0 });
super::op::numbers!(Complex ResolutionSnr = "resolution_snr" by resolution_snr { fwhm_max_px = 2.5, snr_floor_db = 20.0 });
super::op::numbers!(Gather Antialias = "antialias_rolloff" by antialias {
    noise_sigma = 0.0,
    max_inverse_cutoff = 1.0 / 0.6,
});
super::op::opts!(Complex Apodization = "recon_apodization" by apodization {
    window: String = opt_str("hamming"),
    max_strength: f64 = opt(1.0),
});
super::op::numbers!(Complex ZeroFill = "zero_fill_interp" by zero_fill { max_fraction = 0.5 });
super::op::opts!(Complex Gibbs = "gibbs" by gibbs {
    min_truncation_radius: f64 = opt(0.085),
    truncation_fraction: Option<f64> = opt_given(),
});

/// The host kernels: each op's window on `buf`.
macro_rules! on_host {
    ($( $f:ident($t:ty) = $w:ident ),* $(,)?) => {$(
        pub(crate) fn $f(o: &$t, ctx: &Ctx, buf: &mut [C32]) -> Result<Applied> {
            run_window(ctx, buf, $w(o, ctx)?)
        }
    )*};
}
on_host!(
    gibbs(Gibbs) = gibbs_window,
    apodization(Apodization) = apodization_window,
    zero_fill(ZeroFill) = zero_fill_window,
    t2star(T2star) = t2star_window,
    slice_pve(SlicePve) = slice_pve_window
);

pub(crate) fn gibbs_window(o: &Gibbs, ctx: &Ctx) -> Result<Window> {
    let over = ("truncation_fraction", o.truncation_fraction);
    let endpoint = ("min_truncation_radius", o.min_truncation_radius);
    let (given, min_r) = endpoint_override("gibbs", over, endpoint, 0.085)?;
    let t = given.unwrap_or(1.0 - ctx.theta * (1.0 - min_r));
    if t >= 1.0 {
        return Ok(Window::Skip(Applied::Done));
    }
    let [_, _, h, w] = ctx.shape;
    let (ky, kx, t) = (unit_axis(h), unit_axis(w), t as f32);
    let root2 = std::f64::consts::SQRT_2 as f32;
    let m = grid(h, w, ctx.threads, |y, x| {
        let r = (kx[x] * kx[x] + ky[y] * ky[y]).sqrt() / root2;
        if r <= t { 1.0 } else { 0.0 }
    })?;
    Ok(Window::Mul(m, Per::Point))
}

/// The owner's 1-D window of `rho` in `[0, 1]`.
fn window_1d(name: &str) -> Result<fn(f32) -> f32> {
    const PI: f32 = std::f32::consts::PI;
    match name {
        "hamming" => Ok(|r| 0.54 + 0.46 * (PI * r).cos()),
        "hann" => Ok(|r| 0.5 * (1.0 + (PI * r).cos())),
        "fermi" => Ok(|r| 1.0 / (1.0 + ((r - 0.75) / 0.1).exp())),
        _ => Err(Error::Value(format!(
            "unknown window {name:?}; choose from ['fermi', 'hamming', 'hann']"
        ))),
    }
}

pub(crate) fn apodization_window(o: &Apodization, ctx: &Ctx) -> Result<Window> {
    let w1 = window_1d(&o.window)?;
    let s = o.max_strength;
    if ctx.theta <= 0.0 {
        return Ok(Window::Skip(Applied::Done));
    }
    let [_, _, h, w] = ctx.shape;
    let rho = |n| -> Vec<f32> { centred_freqs(n).iter().map(|f| w1(2.0 * f.abs())).collect() };
    let (wy, wx, a) = (rho(h), rho(w), (ctx.theta * s) as f32);
    let m = grid(h, w, ctx.threads, |y, x| 1.0 - a * (1.0 - wy[y] * wx[x]))?;
    Ok(Window::Mul(m, Per::Point))
}

pub(crate) fn zero_fill_window(o: &ZeroFill, ctx: &Ctx) -> Result<Window> {
    let f = o.max_fraction;
    if !(0.0..1.0).contains(&f) {
        return Err(Error::Value(format!(
            "zero_fill_interp: max_fraction must be in [0, 1); got {f:?}"
        )));
    }
    if ctx.theta <= 0.0 {
        return Ok(Window::Skip(Applied::Done));
    }
    let keep_frac = 1.0 - ctx.theta * f;
    let keep = |n: usize| -> Result<Vec<bool>> {
        let k = py_round(finite(n as f64 * keep_frac)?).max(1);
        let lo = -(k.div_euclid(2));
        let hi = k - k.div_euclid(2);
        Ok((0..n as i64)
            .map(|i| (lo..hi).contains(&(i - n as i64 / 2)))
            .collect())
    };
    let [_, _, h, w] = ctx.shape;
    let (ky, kx) = (keep(h)?, keep(w)?);
    let m = grid(
        h,
        w,
        ctx.threads,
        |y, x| if ky[y] && kx[x] { 1.0 } else { 0.0 },
    )?;
    Ok(Window::Mul(m, Per::Point))
}

pub(crate) fn t2star_window(o: &T2star, ctx: &Ctx) -> Result<Window> {
    let echo = o.echo.as_str();
    let spin = match echo {
        "spin" => true,
        "gradient" => false,
        _ => {
            return Err(Error::Value(format!(
                "echo must be 'spin' or 'gradient'; got {echo:?}."
            )));
        }
    };
    let r = (ctx.theta * o.max_readout_over_t2).max(0.0);
    if r.is_nan() || r <= 0.0 {
        return Ok(Window::Skip(Applied::Identity));
    }
    let w = ctx.shape[3];
    let nr = -r as f32;
    let col: Vec<f32> = centred_freqs(w)
        .iter()
        .map(|&f| (nr * if spin { f.abs() } else { f }).exp())
        .collect();
    Ok(Window::Mul(col, Per::Column))
}

pub(crate) fn slice_pve_window(o: &SlicePve, ctx: &Ctx) -> Result<Window> {
    let sigma = ctx.theta * (o.max_kernel_px / 4.0);
    if sigma < 1e-3 {
        return Ok(Window::Skip(Applied::Identity));
    }
    let c = (-2.0 * std::f64::consts::PI.powi(2) * (sigma * sigma)) as f32;
    let col: Vec<f32> = centred_freqs(ctx.shape[3])
        .iter()
        .map(|&f| (c * (f * f)).exp())
        .collect();
    Ok(Window::Mul(col, Per::Column))
}

/// D-`resolution_snr`'s parameters at θ > 0: the PSF's `σ` px (`None` below a 1e-6 px FWHM) and
/// the noise divisors `(f32(θ), f32(10^(floor/20)), f32(sqrt 2))`; `None` at θ <= 0.
pub(crate) type ResPlan = (Option<f64>, (f32, f32, f32));

pub(crate) fn resolution_plan(o: &ResolutionSnr, ctx: &Ctx) -> Option<ResPlan> {
    let t = ctx.theta;
    if t <= 0.0 {
        return None;
    }
    let fwhm = t * o.fwhm_max_px;
    let sigma = (fwhm > 1e-6).then_some(fwhm / 2.35482);
    let den = 10f64.powf(o.snr_floor_db / 20.0) as f32;
    Some((sigma, (t as f32, den, std::f64::consts::SQRT_2 as f32)))
}

fn resolution_snr(o: &ResolutionSnr, ctx: &Ctx, buf: &mut [C32]) -> Result<Applied> {
    let (re, im) = normal_pair(ctx, "re", "im")?;
    let Some((psf, (tf, den, root2))) = resolution_plan(o, ctx) else {
        return Ok(Applied::Done);
    };
    let [_, _, h, w] = ctx.shape;
    let n = ctx.per_sample();
    fft2c(buf, (h, w, 1), Dir::Forward, ctx.threads)?;
    let rms = sample_rms(buf, n, ctx.threads)?;
    let m = match psf {
        Some(sigma) => gaussian(h, w, sigma, ctx.threads, |g| g)?,
        None => Vec::new(),
    };
    let sigma: Vec<f32> = rms.iter().map(|r| tf * r / den / root2).collect();
    let hw = h * w;
    planes(ctx, buf, &[1, 2], None, Steps::Inverse, |p, plane, _| {
        if !m.is_empty() {
            scale_plane(ctx, plane, p, Mul::Real(&m), Per::Point);
        }
        add_noise_at(plane, p * hw, n, &sigma, &re, &im, None)
    })?;
    Ok(Applied::Computed)
}

/// The Gaussian window's exponent scale `f32(-2 π^2 σ^2)`.
pub(crate) fn gaussian_c(sigma: f64) -> f32 {
    (-2.0 * std::f64::consts::PI.powi(2) * (sigma * sigma)) as f32
}

/// `f(exp(f32(-2 π^2 σ^2) (fy^2 + fx^2)))` per `(ky, kx)`, the Gaussian PSF of `σ` px as a
/// k-space window.
fn gaussian(
    h: usize,
    w: usize,
    sigma: f64,
    threads: usize,
    f: impl Fn(f32) -> f32 + Sync,
) -> Result<Vec<f32>> {
    let c = gaussian_c(sigma);
    let (fy, fx) = (centred_freqs(h), centred_freqs(w));
    grid(h, w, threads, |y, x| {
        f((c * (fy[y] * fy[y] + fx[x] * fx[x])).exp())
    })
}

/// The twin's `rf_crosstalk` (`rf_interference.simulate_rf_crosstalk`): `(1 - f) x + f blur(x)`,
/// `blur` the σ = 2 px Gaussian, `f = fraction θ`, as one window `f32(1 - f) + f32(f) G`.
pub(crate) fn rf_crosstalk_window(ctx: &Ctx, fraction: f64) -> Result<Window> {
    let f = fraction * ctx.theta;
    let (keep, mix) = ((1.0 - f) as f32, f as f32);
    let [_, _, h, w] = ctx.shape;
    let m = gaussian(h, w, 2.0, ctx.threads, |g| keep + mix * g)?;
    Ok(Window::Mul(m, Per::Point))
}

/// `antialias_rolloff`'s k-space noise gain `f32(noise_sigma)` (`None`: no noise) and readout
/// column gains (`None` at θ <= 0), after the option check; `None` when it returns `x`.
pub(crate) type AntialiasPlan = (Option<f32>, Option<Vec<f32>>);

pub(crate) fn antialias_plan(o: &Antialias, ctx: &Ctx) -> Result<Option<AntialiasPlan>> {
    let ns = o.noise_sigma;
    if !(ns.is_finite() && ns >= 0.0) {
        return Err(Error::Value(format!(
            "noise_sigma must be a finite number >= 0, got {ns:?}"
        )));
    }
    if ctx.theta <= 0.0 && ns == 0.0 {
        return Ok(None);
    }
    let gain = (ctx.theta > 0.0).then(|| {
        let cutoff = (1.0 / (o.max_inverse_cutoff * ctx.theta)) as f32;
        unit_axis(ctx.shape[3])
            .iter()
            .map(|nu| 1.0 / (1.0 + (nu.abs() / cutoff).powf(8.0)).sqrt())
            .collect()
    });
    Ok(Some(((ns > 0.0).then_some(ns as f32), gain)))
}

/// `out = x` times the readout roll-off, one pass per finite row; with noise, the noise pass first
/// runs on a copy and the roll-off then in place.
fn antialias(o: &Antialias, ctx: &Ctx, x: &[C32], out: &mut [C32]) -> Result<Applied> {
    let plan = antialias_plan(o, ctx)?;
    let (re, im) = normal_pair(ctx, "re", "im")?;
    let Some((noise, gain)) = plan else {
        return Ok(Applied::Identity);
    };
    let [_, _, h, w] = ctx.shape;
    let noisy = noise.is_some();
    if let Some(ns) = noise {
        out.copy_from_slice(x);
        let buf = &mut *out;
        let n = ctx.per_sample();
        fft2c(buf, (h, w, 1), Dir::Forward, ctx.threads)?;
        let sigma: Vec<f32> = sample_rms(buf, n, ctx.threads)?
            .iter()
            .map(|r| ns * r)
            .collect();
        let unit = Some(std::f64::consts::FRAC_1_SQRT_2 as f32);
        planes(ctx, buf, &[1, 2], None, Steps::Inverse, |p, plane, _| {
            add_noise_at(plane, p * h * w, n, &sigma, &re, &im, unit)
        })?;
    }
    let Some(gain) = gain else {
        if !noisy {
            out.copy_from_slice(x);
            return Ok(Applied::Done);
        }
        return Ok(Applied::Computed);
    };
    let m = Mul::Real(&gain);
    match noisy {
        true => scale(out, ctx.shape, m, Per::Column, ctx.threads)?,
        false => scale_from(x, out, ctx.shape, m, Per::Column, ctx.threads)?,
    }
    Ok(Applied::Computed)
}
