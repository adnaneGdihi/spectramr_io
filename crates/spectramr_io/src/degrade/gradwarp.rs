//! Gradient-hardware warps of a slice run as the one-slice slab (family vi), each a pull-back by
//! [`warp_slab`] (`blocks/volume_warp.py::warp_volume`) on the owner's float32 [`slab_grid`].
//!
//! - D69 `gradwarp_residual` (`catalogue/recon_gradwarp.py`): the residual `-ε d_c` of a vendor
//!   correction, `ε = θ eps_max`, `d_c` the volume GNL displacement (`volume/geometric.py::
//!   gnl_displacement_px` at θ = 1): per sample and axis `d = Σ_t c_t z^a y^b x^c` over the 16
//!   monomials of order 2 and 3 in `product(range(4), repeat=3)` order, summed in that order from
//!   zero, `c = f32(randn) f32(7e-5 256)`, on `mm_grid` (unit axes) or `field_coords` (with
//!   `voxel_mm`; `z = 0` on a slice), times `n / 2` or `half / v` px; border padding. Draw `randn`,
//!   48 normals per sample (`per_sample_randn(B, 3, 16)`, axis-major). θ <= 0 returns the
//!   complexified `x`. Bitwise given the draws (float32 products and sums in the owner's order).
//! - D42 `gradient_scaling_drift` (`catalogue/hardware_gradient.py`): FOV scale `1 + ε_a(τ)`,
//!   `ε_a = f32(θ max_scale (f + (1 - f) τ)) s_a`, `s_a = ±1` from `u_a >= 0.5`, rendered in
//!   `n = n_states` states (1 when `static_fraction >= 1`), `τ = p / (n - 1)`, state `p` the
//!   displacement `ε_a (i - N // 2)` with zeros padding; line `ky` takes state `ky n // H`
//!   (`pose_lines_by` through the pose plan [`drift_plan`], `shot_index`, which raises for
//!   `n > H` as the owner's), then `ifft2c`.
//!   Draw `rand`, three uniforms per sample (`per_sample_rand(B, 3)`; the kz sign is unused on a
//!   slice). `voxel_mm` is required and unread, as the owner. Equivalence: the warp bitwise given
//!   the draws, the FFT pair `FFT_RTOL`.
//!
//! Peak memory: one grid, `3 H W` float32, plus `pose_lines_by`'s two image copies for D42. No SIMD
//! dispatch: the dense loop is [`warp_slab`]'s `grid_sample_3d`, scalar to stay bitwise with
//! torch, its taps shared by every coil; the grid build keeps the owner's f32 sum order.

use super::super::core::error::{Error, Result};
use super::super::core::meta::Meta;
use super::super::kernels::interp::grid_sample::Padding;
use super::super::kernels::math::pow_int;
use super::draws::Kind;
use super::grid::{field_axes_3d, mm_axis};
use super::inputs::voxel_mm_or_none;
use super::op_read::retired_repr;
use super::poses::{Poses, Render};
use super::slab::{slab_grid, warp_slab};
use super::{Applied, C32, Ctx};

super::op::opts!(Gather GradwarpResidual = "gradwarp_residual" by gradwarp_residual {
    eps_max: (f64, String) = opt_shown(0.5),
});
super::op::opts!(Complex GradientScalingDrift = "gradient_scaling_drift" by gradient_scaling_drift {
    max_scale: (f64, String) = opt_shown(0.02),
    static_fraction: (f64, String) = opt_shown(0.5),
    n_states: std::result::Result<i64, Meta> = opt_int(8),
});

/// `(a, b, c)` of `z^a y^b x^c`, `2 <= a + b + c <= 3`, in `itertools.product` order.
pub(crate) fn exponents() -> Vec<[u8; 3]> {
    let mut e = Vec::with_capacity(16);
    for a in 0..4u8 {
        for b in 0..4u8 {
            for c in 0..4u8 {
                if (2..=3).contains(&(a + b + c)) {
                    e.push([a, b, c]);
                }
            }
        }
    }
    e
}

/// D69 past its checks: the `(z, y, x)` axes, the voxels per unit of each, `-ε` and the 48
/// coefficients `f32(randn) f32(7e-5 256)` per sample, axis-major.
pub(crate) struct ResidualSetup {
    pub axes: [Vec<f32>; 3],
    pub px: [f32; 3],
    pub neg: f32,
    pub cs: Vec<f32>,
}

impl ResidualSetup {
    /// Sample `s`'s coefficients.
    pub(crate) fn sample(&self, s: usize) -> &[f32] {
        &self.cs[s * 48..][..48]
    }

    /// The displacement `(dz, dy, dx)` in voxels at the normalised `(z, y, x)`, the monomials
    /// `terms` summed in order under `cs`.
    pub(crate) fn at(&self, cs: &[f32], terms: &[[u8; 3]], r: [f32; 3]) -> [f32; 3] {
        let p = r.map(|v| std::array::from_fn::<f32, 4, _>(|e| pow_int(v, e)));
        let mut d = [0f32; 3];
        for (k, &[a, b, c]) in terms.iter().enumerate() {
            let m = p[0][usize::from(a)] * p[1][usize::from(b)] * p[2][usize::from(c)];
            for (axis, d) in d.iter_mut().enumerate() {
                *d += cs[axis * terms.len() + k] * m;
            }
        }
        std::array::from_fn(|a| self.neg * (d[a] * self.px[a]))
    }
}

/// [`residual_plan`] of a slice call.
pub(crate) fn residual_setup(o: &GradwarpResidual, ctx: &Ctx) -> Result<Option<ResidualSetup>> {
    let [_, _, h, w] = ctx.shape;
    residual_plan(o, ctx, [1, h, w], || {
        voxel_mm_or_none(ctx, "gradwarp_residual")
    })
}

/// The checks, axes and draws on a `(D, H, W)` grid of the voxel size `voxel` (`None` at θ <= 0).
pub(crate) fn residual_plan(
    o: &GradwarpResidual,
    ctx: &Ctx,
    n: [usize; 3],
    voxel: impl FnOnce() -> Result<Option<[f64; 3]>>,
) -> Result<Option<ResidualSetup>> {
    let eps_max = o.eps_max.0;
    if eps_max < 0.0 {
        return Err(Error::Value(format!(
            "gradwarp_residual: eps_max must be >= 0; got {}",
            o.eps_max.1
        )));
    }
    let voxel = voxel()?;
    if ctx.theta <= 0.0 {
        return Ok(None);
    }
    let b = ctx.shape[0];
    let t = exponents().len();
    let r = ctx.draw("randn", Kind::Normal, b, 3 * t)?;
    let (axes, px) = field_axes_3d(n, voxel);
    let (scale, neg) = ((7e-5 * 256.0) as f32, -(ctx.theta * eps_max) as f32);
    let mut cs = Vec::with_capacity(b * 3 * t);
    for s in 0..b {
        cs.extend(r.sample(s)?.iter().map(|&v| v * scale));
    }
    Ok(Some(ResidualSetup {
        axes,
        px: px.map(|v| v as f32),
        neg,
        cs,
    }))
}

fn gradwarp_residual(
    o: &GradwarpResidual,
    ctx: &Ctx,
    x: &[C32],
    out: &mut [C32],
) -> Result<Applied> {
    let Some(p) = residual_setup(o, ctx)? else {
        out.copy_from_slice(x);
        return Ok(Applied::Done);
    };
    let [_, c, h, w] = ctx.shape;
    let terms = exponents();
    let n = c * h * w;
    for (s, (src, dst)) in x.chunks_exact(n).zip(out.chunks_exact_mut(n)).enumerate() {
        let cs = p.sample(s);
        let g = slab_grid(h, w, |i| {
            let [_, dy, dx] = p.at(cs, &terms, [0.0, p.axes[1][i / w], p.axes[2][i % w]]);
            (dy, dx)
        });
        warp_slab(&g, [c, h, w], src, dst, Padding::Border, ctx.threads)?;
    }
    Ok(Applied::Computed)
}

/// D42 past its checks (`None` at θ <= 0): the state of every line, then per used state `p` and
/// sample the `(ε_y, ε_x)` scale pair (`[p][s]`), and the `mm_axis` of `H` and `W`.
pub(crate) struct DriftSetup {
    pub lines: Vec<usize>,
    pub eps: Vec<Vec<[f32; 2]>>,
    pub cy: Vec<f32>,
    pub cx: Vec<f32>,
}

/// The owner's checks of D42's options; the number of states (one without a drifting part).
pub(crate) fn drift_checks(o: &GradientScalingDrift) -> Result<usize> {
    let (max, f) = (o.max_scale.0, o.static_fraction.0);
    let states = o.n_states.clone();
    let ok = max >= 0.0 && (0.0..=1.0).contains(&f) && matches!(states, Ok(n) if n >= 1);
    if !ok {
        let n = states.map_or_else(|m| retired_repr(&m), |n| n.to_string());
        return Err(Error::Value(format!(
            "need max_scale >= 0, static_fraction in [0, 1], n_states >= 1; got {}, {}, {n}",
            o.max_scale.1, o.static_fraction.1
        )));
    }
    Ok(match states {
        Ok(n) if f < 1.0 => n as usize,
        _ => 1,
    })
}

/// `|ε|` of state `p` of `n`: `θ max_scale (f + (1 - f) τ)`.
pub(crate) fn drift_state(o: &GradientScalingDrift, theta: f64, (p, n): (usize, usize)) -> f32 {
    let (max, f) = (o.max_scale.0, o.static_fraction.0);
    let tau = if n > 1 {
        p as f64 / (n - 1) as f64
    } else {
        0.0
    };
    (theta * max * (f + (1.0 - f) * tau)) as f32
}

pub(crate) fn drift_setup(o: &GradientScalingDrift, ctx: &Ctx) -> Result<Option<DriftSetup>> {
    let n = drift_checks(o)?;
    voxel_mm_or_none(ctx, "gradient_scaling_drift")?;
    if ctx.theta <= 0.0 {
        return Ok(None);
    }
    let [b, _, h, w] = ctx.shape;
    let u = ctx.draw("rand", Kind::Uniform, b, 3)?;
    if n > h {
        return Err(Error::Value(format!(
            "n_shots must be in [1, {h}], got {n}"
        )));
    }
    let lines: Vec<usize> = (0..h).map(|ky| ky * n / h).collect();
    let signs: Vec<[f32; 2]> = (0..b)
        .map(|s| {
            let us = u.sample(s)?;
            let sign = |v: f32| if v >= 0.5 { 1f32 } else { -1.0 };
            Ok([sign(us[1]), sign(us[2])])
        })
        .collect::<Result<_>>()?;
    let eps = (0..n)
        .map(|p| {
            let e = drift_state(o, ctx.theta, (p, n));
            signs.iter().map(|g| [e * g[0], e * g[1]]).collect()
        })
        .collect();
    Ok(Some(DriftSetup {
        lines,
        eps,
        cy: mm_axis(h, 1.0),
        cx: mm_axis(w, 1.0),
    }))
}

/// D42 as a pose plan: each line's state, rendered by [`Render::Drift`], whole lines only.
pub(crate) fn drift_plan(o: &GradientScalingDrift, ctx: &Ctx) -> Result<Option<Poses>> {
    Ok(
        drift_setup(o, ctx)?.map(|DriftSetup { lines, eps, cy, cx }| Poses {
            lines: Some(lines),
            render: Render::Drift { eps, cy, cx },
            shift: None,
            hybrid: true,
        }),
    )
}

super::op::host!(super::poses::run; gradient_scaling_drift(GradientScalingDrift) = drift_plan);
