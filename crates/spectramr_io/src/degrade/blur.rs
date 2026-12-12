//! Core `gaussian_blur` (`core/metrics/meta_evaluation/simulator.py::degrade_gaussian_blur`), on
//! `kernels::conv::correlate1d_threads`: the separable Gaussian, `sigma = 4 θ + 1e-3` px (θ not
//! clamped), radius `max(ceil(3 sigma), 1)`, weights `exp(-x^2 / (2 sigma^2)) / sum` in float64
//! cast to the input dtype, along W then H, each axis padded by torch's `reflect` (scipy's
//! `mirror`: the edge sample is not repeated). A complex input is filtered as its real and
//! imaginary parts (the owner's kernel is real). torch refuses a radius not below H or W; so does
//! this.
//!
//! Equivalence: the weights are the owner's float32 values; each tap sum accumulates in float64
//! and rounds once, where torch's `conv2d` accumulates in float32 in its own order: allclose, an
//! ulp or two of the output's max. Deterministic, no draws. Peak memory: in place for a real
//! input, one interleaved float32 copy for a complex one, plus the filter's per-thread tiles.

use super::super::core::error::{Error, Result};
use super::super::kernels::conv::{ExtendMode, correlate1d_threads};
use super::{C32, Ctx, DataMut};

/// The owner's weights: float64 Gaussian, normalised, rounded to float32.
pub(crate) fn weights_f32_plain_sum(sigma: f64) -> (usize, Vec<f64>) {
    let r = ((3.0 * sigma).ceil() as i64).max(1);
    let phi: Vec<f64> = (-r..=r)
        .map(|x| (-((x * x) as f64) / (2.0 * sigma * sigma)).exp())
        .collect();
    let s: f64 = phi.iter().sum();
    (
        r as usize,
        phi.iter().map(|v| f64::from((v / s) as f32)).collect(),
    )
}

/// `x` of `dims` (`[N, H, W]` or `[N, H, W, 2]`), filtered along W then H.
fn separable(x: &mut [f32], dims: &[usize], w: &[f64], threads: usize) -> Result<()> {
    correlate1d_threads(None, x, dims, 2, w, ExtendMode::Mirror, threads)?;
    correlate1d_threads(None, x, dims, 1, w, ExtendMode::Mirror, threads)
}

super::op::numbers!(Core CoreGaussianBlur = "gaussian_blur" by core_gaussian_blur {});

/// The radius and weights of a call, refusing a radius not below H or W (torch's `reflect`).
pub(crate) fn blur_setup(ctx: &Ctx) -> Result<(usize, Vec<f64>)> {
    let [_, _, h, wd] = ctx.shape;
    let (r, w) = weights_f32_plain_sum(4.0 * ctx.theta + 1e-3);
    if r >= h || r >= wd {
        return Err(Error::Value(format!(
            "gaussian_blur: padding size should be less than the corresponding input dimension, \
             but got padding ({r}, {r}) for an input of {h} x {wd}"
        )));
    }
    Ok((r, w))
}

fn core_gaussian_blur(_: &CoreGaussianBlur, ctx: &Ctx, out: DataMut) -> Result<()> {
    let [b, c, h, wd] = ctx.shape;
    let (_, w) = blur_setup(ctx)?;
    let n = b * c;
    match out {
        DataMut::Real(x) => separable(x, &[n, h, wd], &w, ctx.threads)?,
        DataMut::Complex(z) => {
            let mut f: Vec<f32> = z.iter().flat_map(|v| [v.re, v.im]).collect();
            separable(&mut f, &[n, h, wd, 2], &w, ctx.threads)?;
            for (v, p) in z.iter_mut().zip(f.as_chunks::<2>().0) {
                *v = C32::new(p[0], p[1]);
            }
        }
    }
    Ok(())
}
