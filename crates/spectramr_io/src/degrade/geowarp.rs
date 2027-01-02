//! D20 `geometric_warp` (`slice2d/geometric.py::degrade_geometric_warp`, family vi), image space:
//! one smooth displacement per call, `dx = Σ_m sin(π fx_m X + π fy_m Y + φ_m)`, `dy = Σ_m cos(π
//! fx_m X - π fy_m Y + φ_m)` on torch's `linspace(-1, 1)` grid, `f = 3 u`, `φ = 2π u`, scaled so
//! the peak displacement is `θ max_amplitude_px` pixels (align_corners units, peak floored at
//! 1e-12), then `grid_sample` (border, align_corners true) of every sample's complex image into
//! the output. θ <= 0 returns the complexified `x`.
//!
//! Draw `rand`, `3 n_modes` uniforms per call (`torch.rand(3, n_modes, 1, 1)`: `fx`, `fy`, `φ`),
//! shared by the batch; natively variates `0 .. 3 n_modes` of the stream, so the field does not
//! depend on θ. Equivalence given the draws: the field in the owner's float32 order (the mode sum
//! in mode order), `sin`/`cos` libm against SLEEF, `θ amp / peak` as torch's `reciprocal(peak) *
//! (θ amp)`; the sampling bitwise given the grid. Peak memory: the grid and the field, `4 H W`
//! float32, beyond the output. No SIMD variant: the grid is `sin`/`cos` bound (libm, scalar) and
//! the sampling is the shared `grid_sample` kernel.
//!
//! D21 `gradient_nonlinearity` (`slice2d/geometric.py::_delegate_gradient_nl` ->
//! `digital_twin/image_geometry.py::simulate_gradient_nonlinearity`): one cubic displacement per
//! call, `d = Σ c_pq x^p y^q` over the seven monomials of order 2 and 3 on the `linspace(-1, 1)`
//! grid, `c = f32(randn f32(256 severity))`, `severity = θ max_severity` unless `severity` is given
//! (raises with a changed endpoint), then `clamp(X + dx, -1, 1)`, `clamp(Y + dy, -1, 1)` and the same
//! sampling. No θ shortcut: at θ = 0 the identity grid still resamples, as the owner's. Draw `randn`,
//! 20 normals per call (`torch.randn(2, 10)` under `rng_scope(seed)`: the `dx` row, then `dy`;
//! columns 0-2 are zeroed). The owner's `max_order` and `sh_coefficients`, which its `**kw` drops,
//! raise here. Equivalence given the draws: the monomials bitwise, the sum in float64 rounded once
//! (the owner's `basis @ c` is a BLAS float32 `sgemv` of unstated order); the sampling bitwise given
//! the grid. Peak memory: the grid, `2 H W` float32.

use super::super::core::error::{Error, Result};
use super::super::core::meta::Meta;
use super::super::kernels::alloc::reserve;
use super::super::kernels::interp::grid_sample::{Padding, grid_sample_2d};
use super::super::kernels::math::axis::linspace_f32;
use super::super::kernels::math::pow_int;
use super::super::kernels::select::peak_abs;
use super::draws::Kind;
use super::kspace::table;
use super::op_read::{endpoint_override, retired_repr};
use super::{Applied, C32, Ctx};

super::op::opts!(Gather GeometricWarp = "geometric_warp" by geometric_warp {
    max_amplitude_px: f64 = opt(16.0),
    n_modes: std::result::Result<i64, Meta> = opt_int(5),
});
super::op::opts!(Gather GradientNonlinearity = "gradient_nonlinearity" by gradient_nonlinearity {
    severity: Option<f64> = opt_given(),
    max_severity: f64 = opt(7e-5),
});

/// D-geometric_warp's checked mode count, at least `min`: 0 on slices, 1 on a volume (the host's and
/// the device sizing's one check).
pub(crate) fn warp_modes(o: &GeometricWarp, min: i64) -> Result<usize> {
    match o.n_modes.clone() {
        Ok(n) if n >= min => Ok(n as usize),
        Ok(n) => Err(Error::Value(format!(
            "geometric_warp: n_modes must be >= {min}; got {n}"
        ))),
        Err(v) => Err(Error::Type(format!(
            "geometric_warp: n_modes must be an int; got {}",
            retired_repr(&v)
        ))),
    }
}

/// D-geometric_warp past its checks: the mode count and its `3 n` uniforms; `None` at θ <= 0.
pub(crate) fn warp_setup(o: &GeometricWarp, ctx: &Ctx) -> Result<Option<(usize, Vec<f32>)>> {
    let modes = warp_modes(o, 0)?;
    if ctx.theta <= 0.0 {
        return Ok(None);
    }
    reserve(modes, 3 * size_of::<f32>(), "geometric_warp", "n_modes")?;
    let r = ctx.draw("rand", Kind::Uniform, 1, 3 * modes)?.sample(0)?;
    Ok(Some((modes, r)))
}

fn geometric_warp(o: &GeometricWarp, ctx: &Ctx, x: &[C32], out: &mut [C32]) -> Result<Applied> {
    let amp = o.max_amplitude_px;
    let Some((modes, r)) = warp_setup(o, ctx)? else {
        out.copy_from_slice(x);
        return Ok(Applied::Done);
    };
    let [_, _, h, w] = ctx.shape;
    let (ys, xs) = (linspace_f32(-1.0, 1.0, h), linspace_f32(-1.0, 1.0, w));
    let (pi, two_pi) = (std::f64::consts::PI as f32, std::f64::consts::TAU as f32);
    let (mut dx, mut dy) = (vec![0f32; h * w], vec![0f32; h * w]);
    for m in 0..modes {
        let (fx, fy, ph) = (r[m] * 3.0, r[modes + m] * 3.0, r[2 * modes + m] * two_pi);
        let (ax, ay) = (fx * pi, fy * pi);
        for (i, (sx, sy)) in dx.iter_mut().zip(dy.iter_mut()).enumerate() {
            let (gx, gy) = (ax * xs[i % w], ay * ys[i / w]);
            *sx += ((gx + gy) + ph).sin();
            *sy += ((gx - gy) + ph).cos();
        }
    }
    let (px, py) = (
        (2.0 / (w.max(2) - 1) as f64) as f32,
        (2.0 / (h.max(2) - 1) as f64) as f32,
    );
    let mag: Vec<f32> = dx
        .iter()
        .zip(&dy)
        .map(|(&u, &v)| {
            let (u, v) = (u / px, v / py);
            (u * u + v * v).sqrt()
        })
        .collect();
    let s = (1.0 / peak_abs(&mag, |v| v, 1e-12)) * (ctx.theta * amp) as f32;
    let mut grid = Vec::with_capacity(2 * h * w);
    for i in 0..h * w {
        grid.extend([xs[i % w] + dx[i] * s, ys[i / w] + dy[i] * s]);
    }
    sample_each(ctx, x, out, &grid)
}

/// Every sample's complex image sampled at one `[H, W, 2]` grid (border, align_corners true).
fn sample_each(ctx: &Ctx, x: &[C32], out: &mut [C32], grid: &[f32]) -> Result<Applied> {
    let [b, c, h, w] = ctx.shape;
    let n = c * h * w;
    for (img, dst) in x.chunks_exact(n).zip(out.chunks_exact_mut(n)).take(b) {
        grid_sample_2d(
            img,
            [1, c, h, w],
            grid,
            [h, w],
            dst,
            Padding::Border,
            true,
            ctx.threads,
        )?;
    }
    Ok(Applied::Computed)
}

/// The order-2 and order-3 monomials `x^p y^q` of `_build_2d_polynomial_basis(max_order=3)`, in
/// its column order from column 3 (columns 0-2, orders 0 and 1, carry zero coefficients).
pub(crate) const GNL_TERMS: [(u8, u8); 7] =
    [(0, 2), (1, 1), (2, 0), (0, 3), (1, 2), (2, 1), (3, 0)];

/// The highest monomial order [`GNL_TERMS`] spans (the owner's `max_order`).
pub(super) fn gnl_max_order() -> u8 {
    GNL_TERMS.iter().map(|(p, q)| p + q).max().unwrap_or(0)
}

/// D-gradient_nonlinearity's 20 coefficients `f64(f32(randn) f32(severity 256))`.
pub(crate) fn gnl_coefficients(o: &GradientNonlinearity, ctx: &Ctx) -> Result<Vec<f64>> {
    let axis = "gradient_nonlinearity";
    let (over, endpoint) = (("severity", o.severity), ("max_severity", o.max_severity));
    let (given, max) = endpoint_override(axis, over, endpoint, 7e-5)?;
    let severity = given.unwrap_or(ctx.theta * max);
    let r = ctx.draw("randn", Kind::Normal, 1, 20)?.sample(0)?;
    let scale = (severity * 256.0) as f32;
    Ok(r.iter().map(|&v| (v * scale) as f64).collect())
}

pub(super) fn gradient_nonlinearity(
    o: &GradientNonlinearity,
    ctx: &Ctx,
    x: &[C32],
    out: &mut [C32],
) -> Result<Applied> {
    let c = gnl_coefficients(o, ctx)?;
    let [_, _, h, w] = ctx.shape;
    let (ys, xs) = (linspace_f32(-1.0, 1.0, h), linspace_f32(-1.0, 1.0, w));
    let grid = table(h, 2 * w, ctx.threads, |y, row| {
        for (i, pair) in row.as_chunks_mut::<2>().0.iter_mut().enumerate() {
            let (xv, yv) = (xs[i], ys[y]);
            let (mut dx, mut dy) = (0f64, 0f64);
            for (k, &(p, q)) in GNL_TERMS.iter().enumerate() {
                let m = (pow_int(xv, p.into()) * pow_int(yv, q.into())) as f64;
                dx += m * c[3 + k];
                dy += m * c[13 + k];
            }
            pair[0] = (xv + dx as f32).clamp(-1.0, 1.0);
            pair[1] = (yv + dy as f32).clamp(-1.0, 1.0);
        }
    })?;
    sample_each(ctx, x, out, &grid)
}
