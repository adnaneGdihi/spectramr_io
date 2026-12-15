//! Additive noise on device batches (`noise.cu`): D1 `complex_gaussian` (natively the image gains
//! `sigma n`, as the host's native branch: `ifft2c` is unitary, so no transform runs) and the core
//! library's `gaussian_noise` / `rician_noise`, which run in the input's own dtype. The draw
//! layouts are the host's `Src` counters; the statistics are fixed-order float64 partials.

use crate::backend::cuda::degrade::WsCtx;
use crate::backend::cuda::degrade::kplan::native_only;
use crate::backend::cuda::degrade::{BLOCK, Call, Dev, Outcome, RBLK};
use crate::backend::cuda::runtime::rt::{Arg, Launch};
use crate::core::error::Result;
use crate::core::meta::Meta;
use crate::degrade::draws::{Kind, Src};
use crate::degrade::noise::{ComplexGaussian, complex_gaussian_den, normal_pair};
use crate::degrade::op::{OpSpec, bind};
use crate::degrade::{Ctx, Pool};

type Opts<'a> = &'a [(String, Meta)];

fn u(v: usize) -> Arg {
    Arg::U(v as u32)
}

/// `(seed, stride, offset)` of a native normal draw.
pub(super) fn normal(src: &Src) -> Result<(u64, u64, u64)> {
    match src.counters() {
        Some((st, Kind::Normal, stride, off)) => Ok((st.seed(), stride, off)),
        _ => Err(native_only()),
    }
}

/// `out = x + noise` with the pair `(re, im)` (`im` unread in mode 2), `spg` samples per sigma.
fn add(
    dev: &Dev,
    io: (u64, u64),
    sigma: u64,
    spg: usize,
    mode: u32,
    re: &Src,
    im: Option<&Src>,
) -> Result<()> {
    let (seed, stride, off_re) = normal(re)?;
    let off_im = match im {
        Some(s) => normal(s)?.2,
        None => 0,
    };
    let [_, c, h, w] = dev.shape;
    let n = dev.elems();
    let mut a = [
        Arg::P(io.0),
        Arg::P(io.1),
        Arg::P(sigma),
        Arg::L(n as u64),
        Arg::L((c * h * w) as u64),
        u(spg),
        Arg::U(mode),
        Arg::L(seed),
        Arg::L(stride),
        Arg::L(off_re),
        Arg::L(off_im),
    ];
    dev.run("ns_add", n, &mut a)
}

/// D1 `complex_gaussian` on complex `(x, out)`.
pub(super) fn complex_gaussian(
    dev: &Dev,
    ctx: &Ctx,
    opts: Opts,
    io: (u64, u64),
) -> Result<Outcome> {
    cg_with(
        dev,
        ctx,
        &bind(&ComplexGaussian::SPEC, opts, ComplexGaussian::read)?,
        io,
    )
}

/// [`complex_gaussian`] with bound options (the twin's `noise` stage).
pub(super) fn cg_with(
    dev: &Dev,
    ctx: &Ctx,
    o: &ComplexGaussian,
    io: (u64, u64),
) -> Result<Outcome> {
    let (re, im) = normal_pair(ctx, "re", "im")?;
    let (den, root2) = complex_gaussian_den(o, ctx);
    let b = dev.shape[0];
    let per = ctx.per_sample();
    let (part, sigma) = (dev.at(dev.lay.part), dev.at(dev.lay.sigma));
    let mut a = [Arg::P(io.0), Arg::P(part), Arg::L(per as u64), Arg::F(1.0)];
    dev.l
        .run("st_sumsq", (RBLK as u32, b as u32), BLOCK, &mut a)?;
    let mut a = [
        Arg::P(part),
        Arg::P(sigma),
        u(b),
        Arg::D(per as f64),
        Arg::F(den),
        Arg::F(root2),
    ];
    dev.run("ns_cg_sigma", b, &mut a)?;
    add(dev, io, sigma, 1, 0, &re, Some(&im))?;
    Ok(Outcome::Computed)
}

/// The group means (float64) of the core sigma, past the shared layout.
pub(super) fn core_extra(call: &Call, _: Opts, _: &Launch, _: &WsCtx) -> Result<usize> {
    Ok(8 * call.shape[0])
}

/// Core noise in the input's dtype: sigma over the call or each sample (`Pool`), then the add.
fn core(dev: &Dev, ctx: &Ctx, real: bool, io: (u64, u64), rician: bool) -> Result<()> {
    let [b, ..] = dev.shape;
    let total = dev.elems();
    let groups = match ctx.pool {
        Pool::Call => 1,
        Pool::Sample => b,
    };
    let per = total / groups;
    let (part, sigma, mean) = (
        dev.at(dev.lay.part),
        dev.at(dev.lay.sigma),
        dev.at(dev.lay.extra),
    );
    let cplx = Arg::U((!real).into());
    for pass in 0..2u32 {
        let mut a = [
            Arg::P(io.0),
            Arg::P(part),
            Arg::L(per as u64),
            cplx,
            Arg::U(pass),
            Arg::P(mean),
        ];
        dev.l
            .run("ns_sum", (RBLK as u32, groups as u32), BLOCK, &mut a)?;
        if pass == 0 {
            let mut a = [Arg::P(part), Arg::P(mean), u(groups), Arg::D(per as f64)];
            dev.run("ns_mean", groups, &mut a)?;
        }
    }
    let dof = per as f64 - 1.0;
    let mut a = [
        Arg::P(part),
        Arg::P(sigma),
        u(groups),
        Arg::D(dof),
        Arg::D(ctx.theta),
    ];
    dev.run("ns_core_sigma", groups, &mut a)?;
    let n = ctx.per_sample();
    let spg = b / groups;
    if real && !rician {
        let re = ctx.draw("re", Kind::Normal, b, n)?;
        return add(dev, io, sigma, spg, 2, &re, None);
    }
    let (re, im) = normal_pair(ctx, "re", "im")?;
    let mode = match (real, rician) {
        (false, false) => 0,
        (false, true) => 1,
        _ => 3,
    };
    add(dev, io, sigma, spg, mode, &re, Some(&im))
}

pub(super) fn gaussian_noise(
    dev: &Dev,
    ctx: &Ctx,
    _: Opts,
    real: bool,
    io: (u64, u64),
) -> Result<()> {
    core(dev, ctx, real, io, false)
}

pub(super) fn rician_noise(
    dev: &Dev,
    ctx: &Ctx,
    _: Opts,
    real: bool,
    io: (u64, u64),
) -> Result<()> {
    core(dev, ctx, real, io, true)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn u_refuses_rather_than_truncates() {
        assert!(matches!(u(7), Arg::U(7)));
        assert!(matches!(u(u32::MAX as usize + 2), Arg::Over(v) if v == u32::MAX as u64 + 2));
    }
}
