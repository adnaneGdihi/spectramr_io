//! Coil axes on 2-D k-space: D50 `coil_dropout` (`catalogue/receive_adc.py`, `SLICE_2D`), through
//! the coil-selection kernels of `coils/dropout.rs`, and D44 `correlated_coil_noise` (below).
//!
//! `n_drop = min(ceil(θ f C - 1e-9), C // 2)` coils die: `full` zeroes them, `partial` zeroes
//! their k-space lines from `first` on and returns the `ifft2c` (acquisition order is `ky`, the
//! order of the geometry the 2-D kernel resolves); the other coils are `x` untouched. θ = 0
//! returns `x` after the options are validated.
//!
//! Draws: the owner's `rand` is `C + 1` float32 uniforms per sample, the `n_drop` smallest of the
//! first `C` die and `first = floor(u_C H)`. Natively a per-sample permutation's first `n_drop`
//! coils die and `first` is uniform in `[0, H)` (`d50_dead_stream`): equal in distribution, and
//! the dead set is nested in θ.
//!
//! Equivalence given the owner's draws: `full` is bitwise; `partial` is the FFT pair against
//! torch's (`FFT_RTOL` in the tests). Peak memory: in place, plus the FFT's per-thread tiles.

use super::super::coils::apply::{ZeroRule, zero_coils_threads};
use super::super::coils::dropout::{d50_dead_from, d50_dead_stream, d50_n_drop};
use super::super::core::error::{Error, Result, positive};
use super::super::core::names::{List, Names};
use super::super::kernels::fft::Dir;
use super::super::kernels::linalg::chol::cholesky;
use super::super::kernels::linalg::mix::mix_threads;
use super::super::kernels::linalg::{Planes, PlanesMut};
use super::super::kernels::math::canon::canonical_nan;
use super::covariance::coil_noise_factor;
use super::draws::Src;
use super::kspace::{Steps, fft2c, in_kspace, planes};
use super::noise::{add_noise, add_scaled, normal_pair, sample_rms};
use super::{Applied, C32, Ctx};

/// The profile's `n_coils`, when given, must be the input's coil count.
fn check_n_coils(n_coils: Option<usize>, c: usize) -> Result<()> {
    match n_coils {
        Some(n) if n != c => Err(Error::Value(format!(
            "the scanner profile declares n_coils={n} but the input has {c} channels"
        ))),
        _ => Ok(()),
    }
}

const MODE: Names<bool> = Names::pairs(
    &[("full", false), ("partial", true)],
    "coil_dropout mode must be one of {legal}, got '{name}'",
    List::Parens,
);

super::op::opts!(Complex CoilDropout = "coil_dropout" by coil_dropout {
    mode: String = opt_str("full"),
    n_coils: Option<usize> = opt_count(),
    max_fraction: f64 = opt(0.5),
});
super::op::opts!(Complex CorrelatedCoilNoise = "correlated_coil_noise" by correlated_coil_noise {
    n_coils: Option<usize> = opt_count(),
    sigma_max: f64 = opt(0.3),
});

/// D50's dead coils (`B C` flags), each sample's first zeroed line and the mode (`partial`).
pub(crate) type Dropout = (Vec<bool>, Vec<usize>, bool);

/// [`Dropout`] after the option checks; `None` at θ <= 0 (the owner returns `x`).
pub(crate) fn dropout_plan(o: &CoilDropout, ctx: &Ctx) -> Result<Option<Dropout>> {
    let partial = MODE.parse(&o.mode)?;
    let [b, c, h, _] = ctx.shape;
    check_n_coils(o.n_coils, c)?;
    let n_drop = d50_n_drop(ctx.theta, o.max_fraction, c)?;
    if ctx.theta <= 0.0 {
        return Ok(None);
    }
    let given = ctx.draws.take("rand");
    if let Some(u) = given
        && u.len() != b * (c + 1)
    {
        return Err(Error::Value(format!(
            "draw \"rand\" has {} values, want {}",
            u.len(),
            b * (c + 1)
        )));
    }
    let mut dead = vec![false; b * c];
    let mut first = vec![0usize; b];
    for (s, (d, f)) in dead.chunks_mut(c).zip(&mut first).enumerate() {
        *f = match given {
            Some(u) => d50_dead_from(&u[s * (c + 1)..(s + 1) * (c + 1)], n_drop, h, d)?,
            None => d50_dead_stream(&ctx.stream()?, s as u64, n_drop, h, d)?,
        };
    }
    Ok(Some((dead, first, partial)))
}

fn coil_dropout(o: &CoilDropout, ctx: &Ctx, buf: &mut [C32]) -> Result<Applied> {
    let Some((dead, first, partial)) = dropout_plan(o, ctx)? else {
        return Ok(Applied::Identity);
    };
    let [b, c, h, w] = ctx.shape;
    if !partial {
        let rule = ZeroRule::Select;
        zero_coils_threads(None, (b, c, h * w), 1, &dead, None, rule, buf, ctx.threads)?;
        return Ok(Applied::Done);
    }
    in_kspace(ctx, buf, &[1, 2], Some(&dead), |p, plane, _| {
        plane[first[p / c].min(h) * w..].fill(C32::new(0.0, 0.0));
        Ok(())
    })?;
    // Live planes are moves and keep their bytes; the dead ones went through the FFT pair.
    for (plane, _) in buf.chunks_mut(h * w).zip(&dead).filter(|(_, d)| **d) {
        canonical_nan(plane);
    }
    Ok(Applied::Done)
}

/// D44 `correlated_coil_noise` (`catalogue/receive_noise.py`): k-space gains `s L w`, `w` complex
/// white (`(n_re + i n_im) sqrt(0.5)`, draws `re`, `im` in `per_sample_normal_pair`'s layout),
/// `L` the Cholesky factor of the synthetic coil correlation `0.3^|i - j|` (diagonal mean one),
/// `s = f32(θ sigma_max) rms`, `rms` the sample's k-space RMS floored at 1e-8. The owner's
/// `coil_covariance` is the named input ([`coil_noise_factor`]), else `Σ_ij = 0.3^|i-j|`. θ <= 0 returns `x` untouched, after the options
/// are checked. The coil mixing is `kernels::linalg::mix` (coil-order sums where the owner runs a
/// complex `einsum`): `FFT_RTOL` given the owner's draws; natively one white field at every θ,
/// scaled by θ (nested). Peak memory: two complex copies (`w`, `L w`) plus the FFT tiles.
/// D44's coil factor `L`, gain `f32(θ sigma_max)` and white-noise draws; `None` at θ <= 0, after
/// the options are checked (the owner returns `x`).
pub(crate) struct CorrPlan<'a> {
    pub l: Vec<C32>,
    pub g: f32,
    pub re: Src<'a>,
    pub im: Src<'a>,
}

pub(crate) fn corr_plan<'a>(
    o: &CorrelatedCoilNoise,
    ctx: &Ctx<'a>,
) -> Result<Option<CorrPlan<'a>>> {
    let c = ctx.shape[1];
    check_n_coils(o.n_coils, c)?;
    let sigma_max = positive("sigma_max", o.sigma_max)?;
    let (re, im) = normal_pair(ctx, "re", "im")?;
    let rho: Vec<f64> = (0..c * c)
        .map(|i| 0.3f64.powi((i / c).abs_diff(i % c) as i32))
        .collect();
    let l: Vec<C32> = match ctx.inputs.get("coil_covariance") {
        Some(a) => coil_noise_factor(a, c)?,
        None => cholesky(&rho, c)?
            .iter()
            .map(|&v| C32::new(v as f32, 0.0))
            .collect(),
    };
    if ctx.theta <= 0.0 {
        return Ok(None);
    }
    let g = (ctx.theta * sigma_max) as f32;
    Ok(Some(CorrPlan { l, g, re, im }))
}

fn correlated_coil_noise(o: &CorrelatedCoilNoise, ctx: &Ctx, buf: &mut [C32]) -> Result<Applied> {
    let Some(plan) = corr_plan(o, ctx)? else {
        return Ok(Applied::Identity);
    };
    let [_, c, h, w] = ctx.shape;
    fft2c(buf, (h, w, 1), Dir::Forward, ctx.threads)?;
    let (sigma, z) = coloured_noise(&plan, ctx, buf)?;
    let hw = h * w;
    planes(ctx, buf, &[1, 2], None, Steps::Inverse, |p, plane, _| {
        let s = sigma[p / c];
        for (d, v) in plane.iter_mut().zip(&z[p * hw..(p + 1) * hw]) {
            add_scaled(d, *v, None, s);
        }
        Ok(())
    })?;
    Ok(Applied::Computed)
}

/// Each sample's noise scale `g rms(k)` and its coloured white field `L w`, over the k-space `k`.
pub(crate) fn coloured_noise(p: &CorrPlan, ctx: &Ctx, k: &[C32]) -> Result<(Vec<f32>, Vec<C32>)> {
    let [b, c, h, w] = ctx.shape;
    let n = c * h * w;
    let sigma: Vec<f32> = sample_rms(k, n, ctx.threads)?
        .iter()
        .map(|r| p.g * r)
        .collect();
    let mut white = vec![C32::new(0.0, 0.0); k.len()];
    let unit = Some(std::f64::consts::FRAC_1_SQRT_2 as f32);
    add_noise(
        &mut white,
        n,
        &vec![1.0; b],
        &p.re,
        &p.im,
        unit,
        ctx.threads,
    )?;
    let mut z = vec![C32::new(0.0, 0.0); k.len()];
    mix_threads(
        &p.l,
        false,
        Planes::Complex(&white),
        (b, c, h * w),
        c,
        PlanesMut::Complex(&mut z),
        ctx.threads,
    )?;
    Ok((sigma, z))
}
