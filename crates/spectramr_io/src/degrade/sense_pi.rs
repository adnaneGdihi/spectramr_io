//! D65 `pi_residual_aliasing` (`catalogue/recon_sense.py::pi_residual_volume`): the
//! coil images plus `S_c (m' - m)`, `m` and `m'` the unfoldings ([`Sense::unfold_difference`]) of
//! the data aliased with the true maps `S` with `S` and with `S (1 + eps)`. `eps` is one smooth
//! unit-peak field per coil (`smooth::smooth_field`, four modes of 1.5 cycles; draw `eps`, the
//! owner's `per_sample_rand(B C, 4, 4)`) times `f32(θ eps_max)`. The channels are the coils; maps,
//! `Psi^-1` and draws as D64 (`sense.rs`). θ <= 0 returns `x` after `eps_max` is checked.
//! Equivalence and memory: `sense.rs`.

use super::super::core::error::{Error, Result};
use super::super::core::meta::Meta;
use super::super::core::scoped_par;
use super::super::kernels::linalg::C64;
use super::draws::Kind;
use super::sense::{Grid, Setup, leave_draws};
use super::smooth::smooth_field;
use super::{Applied, C32, Ctx};

super::op::opts!(Complex PiResidualAliasing = "pi_residual_aliasing" by pi_residual_aliasing {
    acceleration: Option<Meta> = opt_raw(),
    caipi_shift: Option<Meta> = opt_raw(),
    eps_max: (f64, String) = opt_shown(0.2),
});

/// D65's checks, maps, the `eps` uniforms (`16 C` a sample) and `f32(θ eps_max)`; `None` when θ <=
/// 0 returns `x`.
pub(crate) fn pi_setup(
    o: &PiResidualAliasing,
    ctx: &Ctx,
    grid: &Grid,
) -> Result<Option<(Setup, Vec<f32>, f32)>> {
    const NAME: &str = "pi_residual_aliasing";
    let eps_max = o.eps_max.0;
    if eps_max < 0.0 {
        return Err(Error::Value(format!(
            "{NAME}: eps_max must be >= 0; got {}",
            o.eps_max.1
        )));
    }
    if ctx.theta <= 0.0 {
        leave_draws(ctx, &["csm", "eps"]);
        return Ok(None);
    }
    let [b, c, _, _] = ctx.shape;
    let stride = c * 24;
    let pi = (&o.acceleration, &o.caipi_shift);
    let setup = Setup::new(ctx, NAME, grid, c, (stride, 0), pi)?;
    let u = ctx.draw_at("eps", Kind::Uniform, b, c * 16, stride, c * 8)?;
    Ok(Some((setup, u.all(b)?, (ctx.theta * eps_max) as f32)))
}

fn pi_residual_aliasing(o: &PiResidualAliasing, ctx: &Ctx, buf: &mut [C32]) -> Result<Applied> {
    let grid = Grid::of_slice(ctx, "pi_residual_aliasing")?;
    let Some((setup, u, amp)) = pi_setup(o, ctx, &grid)? else {
        return Ok(Applied::Identity);
    };
    let [_, _, h, w] = ctx.shape;
    add_residual(&setup, (&u, amp), ctx, buf, |modes| {
        let mut eps = Vec::with_capacity(modes.len() / 16 * h * w);
        for r in modes.chunks(16) {
            eps.extend(smooth_field(r, 1.5, h, w, ctx.threads)?);
        }
        Ok(eps)
    })
}

/// D65 past its checks, in place; `smooth` gives the unit-peak field per coil of its uniforms.
pub(super) fn add_residual(
    setup: &Setup,
    (u, amp): (&[f32], f32),
    ctx: &Ctx,
    buf: &mut [C32],
    smooth: impl Fn(&[f32]) -> Result<Vec<f32>>,
) -> Result<Applied> {
    let [_, c, h, w] = ctx.shape;
    let hw = h * w;
    let sense = setup.sense(w);
    for (s, x) in buf.chunks_mut(c * hw).enumerate() {
        let csm = setup.csm(ctx, s)?;
        let mut eps = smooth(&u[16 * c * s..][..16 * c])?;
        eps.iter_mut().for_each(|v| *v *= amp);
        let m = sense.unfold_difference(&csm, &eps, x, ctx.threads)?;
        let threads = scoped_par::threads_for(x.len() * 8, ctx.threads);
        scoped_par::try_for_each_run(x, hw, threads, |first, run| -> Result<()> {
            for (k, plane) in run.chunks_mut(hw).enumerate() {
                let maps = &csm[(first + k) * hw..(first + k + 1) * hw];
                for ((d, sv), dm) in plane.iter_mut().zip(maps).zip(&m) {
                    let r = to32(*sv) * dm;
                    *d = C32::new(d.re + r.re, d.im + r.im);
                }
            }
            Ok(())
        })?;
    }
    Ok(Applied::Computed)
}

fn to32(z: C64) -> C32 {
    C32::new(z.re as f32, z.im as f32)
}
