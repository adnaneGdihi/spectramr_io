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
//!   ([`pose_lines_by`], `shot_index`, which raises for `n > H` as the owner's), then `ifft2c`.
//!   Draw `rand`, three uniforms per sample (`per_sample_rand(B, 3)`; the kz sign is unused on a
//!   slice). `voxel_mm` is required and unread, as the owner. Equivalence: the warp bitwise given
//!   the draws, the FFT pair `FFT_RTOL`.
//!
//! Peak memory: one grid, `3 H W` float32, plus [`pose_lines_by`]'s two image copies for D42. No SIMD
//! dispatch: the dense loop is [`warp_slab`]'s `grid_sample_3d`, scalar to stay bitwise with
//! torch, its taps shared by every coil; the grid build keeps the owner's f32 sum order.

use super::super::core::error::{Error, Result};
use super::super::kernels::fft::Dir;
use super::super::kernels::interp::grid_sample::Padding;
use super::draws::Kind;
use super::grid::{field_axes, unit_axis};
use super::inputs::voxel_mm_or_none;
use super::kspace::fft2c;
use super::slab::{slab_grid, warp_slab};
use super::warp::pose_lines_by;
use super::{Applied, C32, Ctx, Opt};

/// `(a, b, c)` of `z^a y^b x^c`, `2 <= a + b + c <= 3`, in `itertools.product` order.
fn exponents() -> Vec<[u8; 3]> {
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

/// `v ** p` as torch's `pow` with a small integer exponent.
fn pow(v: f32, p: u8) -> f32 {
    match p {
        0 => 1.0,
        1 => v,
        2 => v * v,
        _ => v * v * v,
    }
}

fn repr(ctx: &Ctx, name: &str, v: f64) -> String {
    ctx.opt_raw(name)
        .map_or_else(|| Opt::Num(v).py_repr(), Opt::py_repr)
}

pub(super) fn gradwarp_residual(ctx: &Ctx, x: &[C32], out: &mut [C32]) -> Result<Applied> {
    let eps_max = ctx.opt("eps_max", 0.5)?;
    if eps_max < 0.0 {
        return Err(Error::Value(format!(
            "gradwarp_residual: eps_max must be >= 0; got {}",
            repr(ctx, "eps_max", eps_max)
        )));
    }
    let voxel = voxel_mm_or_none(ctx, "gradwarp_residual")?;
    if ctx.theta <= 0.0 {
        out.copy_from_slice(x);
        return Ok(Applied::Done);
    }
    let [b, c, h, w] = ctx.shape;
    let terms = exponents();
    let r = ctx.draw("randn", Kind::Normal, b, 3 * terms.len())?;
    let ((ys, xs), (fy, fx)) = match voxel {
        None => (
            (unit_axis(h), unit_axis(w)),
            (h as f64 / 2.0, w as f64 / 2.0),
        ),
        Some(v) => {
            let half = ((h / 2) as f64 * v[1]).max((w / 2) as f64 * v[2]);
            let half = if half == 0.0 { 1.0 } else { half };
            (field_axes(h, w, voxel), (half / v[1], half / v[2]))
        }
    };
    let (scale, neg) = ((7e-5 * 256.0) as f32, -(ctx.theta * eps_max) as f32);
    let (fy, fx) = (fy as f32, fx as f32);
    let n = c * h * w;
    for (s, (src, dst)) in x.chunks_exact(n).zip(out.chunks_exact_mut(n)).enumerate() {
        let cs: Vec<f32> = r.sample(s)?.iter().map(|&v| v * scale).collect();
        let t = terms.len();
        let g = slab_grid(h, w, |i| {
            let (yv, xv) = (ys[i / w], xs[i % w]);
            let (mut dy, mut dx) = (0f32, 0f32);
            for (k, &[a, e_y, e_x]) in terms.iter().enumerate() {
                let m = pow(0.0, a) * pow(yv, e_y) * pow(xv, e_x);
                dy += cs[t + k] * m;
                dx += cs[2 * t + k] * m;
            }
            (neg * (dy * fy), neg * (dx * fx))
        });
        warp_slab(&g, [c, h, w], src, dst, Padding::Border, ctx.threads)?;
    }
    Ok(Applied::Done)
}

pub(super) fn gradient_scaling_drift(ctx: &Ctx, buf: &mut [C32]) -> Result<Applied> {
    let max = ctx.opt("max_scale", 0.02)?;
    let f = ctx.opt("static_fraction", 0.5)?;
    let states = ctx.opt_int("n_states", 8);
    let ok = max >= 0.0 && (0.0..=1.0).contains(&f) && matches!(states, Ok(n) if n >= 1);
    if !ok {
        let n = states.map_or_else(Opt::py_repr, |n| n.to_string());
        return Err(Error::Value(format!(
            "need max_scale >= 0, static_fraction in [0, 1], n_states >= 1; got {}, {}, {n}",
            repr(ctx, "max_scale", max),
            repr(ctx, "static_fraction", f)
        )));
    }
    voxel_mm_or_none(ctx, "gradient_scaling_drift")?;
    if ctx.theta <= 0.0 {
        return Ok(Applied::Done);
    }
    let [b, c, h, w] = ctx.shape;
    let u = ctx.draw("rand", Kind::Uniform, b, 3)?;
    let n = if f >= 1.0 {
        1
    } else {
        states.unwrap_or(1) as u64
    };
    if n > h as u64 {
        return Err(Error::Value(format!(
            "n_shots must be in [1, {h}], got {n}"
        )));
    }
    let lines: Vec<usize> = (0..h as u64)
        .map(|ky| (ky * n / h as u64) as usize)
        .collect();
    let centred = |len: usize| -> Vec<f32> {
        (0..len)
            .map(|i| (i as i64 - (len / 2) as i64) as f32)
            .collect()
    };
    let (cy, cx) = (centred(h), centred(w));
    let signs: Vec<[f32; 2]> = (0..b)
        .map(|s| {
            let us = u.sample(s)?;
            let sign = |v: f32| if v >= 0.5 { 1f32 } else { -1.0 };
            Ok([sign(us[1]), sign(us[2])])
        })
        .collect::<Result<_>>()?;
    pose_lines_by(ctx, buf, &lines, |s, p, src, dst| {
        let tau = if n > 1 {
            p as f64 / (n - 1) as f64
        } else {
            0.0
        };
        let e = (ctx.theta * max * (f + (1.0 - f) * tau)) as f32;
        let (ey, ex) = (e * signs[s][0], e * signs[s][1]);
        let g = slab_grid(h, w, |i| (ey * cy[i / w], ex * cx[i % w]));
        warp_slab(&g, [c, h, w], src, dst, Padding::Zeros, ctx.threads)?;
        Ok(true)
    })?;
    fft2c(buf, (h, w, 1), Dir::Inverse, ctx.threads)?;
    Ok(Applied::Done)
}
