//! The core library's `gamma`, `contrast`, `bias_field` and `gaussian_blur` on device batches, in
//! the input's dtype. The draws, exponent, slope, field axes and blur weights are the host's own
//! functions (`degrade::level`, `degrade::blur`); the kernels (core_lv.cu) evaluate the host's
//! float32 expressions in its order. `gamma`'s power is float64 `pow` rounded once (libm `powf`
//! is correctly rounded in practice); the contrast mean is a float64 sum in a fixed tree order
//! against the host's, both rounded once; the blur taps are bitwise the host's `correlate1d`.
//! Workspace: the extra region (`*_extra`), nothing else; no host sync.

use crate::backend::cuda::degrade::WsCtx;
use crate::backend::cuda::degrade::{BLOCK, Dev};
use crate::backend::cuda::runtime::rt::{Arg, Launch};
use crate::core::error::{Error, Result};
use crate::core::meta::Meta;
use crate::degrade::blur::{blur_setup, weights};
use crate::degrade::level::{bias_field_setup, contrast_slope, gamma_exponent};
use crate::degrade::{Call, Ctx, Pool};

type Opts<'a> = &'a [(String, Meta)];

/// Partial sums per contrast group (`RBLK` in kernels.cu).
const RBLK: usize = 256;

fn io_args(io: (u64, u64), n: usize) -> [Arg; 3] {
    [Arg::P(io.0), Arg::P(io.1), Arg::L(n as u64)]
}

pub(super) fn gamma(dev: &Dev, ctx: &Ctx, _: Opts, real: bool, io: (u64, u64)) -> Result<()> {
    let g = gamma_exponent(ctx)?;
    let n = dev.elems();
    let [x, o, t] = io_args(io, n);
    dev.run(
        "cl_gamma",
        n,
        &mut [x, o, t, Arg::U((!real).into()), Arg::F(g)],
    )
}

pub(super) fn bias_field(dev: &Dev, ctx: &Ctx, _: Opts, real: bool, io: (u64, u64)) -> Result<()> {
    let [_, _, h, w] = dev.shape;
    let ([t, a, b], xs, ys) = bias_field_setup(ctx)?;
    let ax = dev.at(dev.lay.extra);
    dev.l.upload(ax, &[ys, xs].concat())?;
    let n = dev.elems();
    let mut args = [
        Arg::P(io.0),
        Arg::P(io.1),
        Arg::P(ax),
        Arg::U(h as u32),
        Arg::U(w as u32),
        Arg::L(n as u64),
        Arg::U((!real).into()),
        Arg::F(t),
        Arg::F(a),
        Arg::F(b),
    ];
    dev.run("cl_bias", n, &mut args)
}

pub(super) fn bias_field_extra(call: &Call, _: Opts, _: &Launch, _: &WsCtx) -> Result<usize> {
    Ok(4 * (call.shape[2] + call.shape[3]))
}

pub(super) fn contrast(dev: &Dev, ctx: &Ctx, _: Opts, real: bool, io: (u64, u64)) -> Result<()> {
    let s = contrast_slope(ctx)?;
    let n = dev.elems();
    if n == 0 {
        return Err(Error::Value("contrast of an empty input".into()));
    }
    let groups = match ctx.pool {
        Pool::Call => 1,
        Pool::Sample => dev.shape[0],
    };
    let per = n / groups;
    let cplx = Arg::U((!real).into());
    let part = dev.at(dev.lay.extra);
    let mean = part + (16 * RBLK * groups) as u64;
    let mut a = [Arg::P(io.0), Arg::P(part), Arg::L(per as u64), cplx];
    dev.l
        .run("cl_sum", (RBLK as u32, groups as u32), BLOCK, &mut a)?;
    let mut a = [
        Arg::P(part),
        Arg::P(mean),
        Arg::U(groups as u32),
        Arg::D(per as f64),
    ];
    dev.run("cl_mean", groups, &mut a)?;
    let [x, o, t] = io_args(io, n);
    let mut a = [x, o, Arg::P(mean), Arg::L(per as u64), t, cplx, Arg::F(s)];
    dev.run("cl_contrast", n, &mut a)
}

pub(super) fn contrast_extra(call: &Call, _: Opts, _: &Launch, _: &WsCtx) -> Result<usize> {
    Ok(16 * RBLK * call.shape[0] + 8 * call.shape[0])
}

/// The weights from the centre outward (`w[r + j]`), after checking they are symmetric, the
/// case whose order the kernel follows (true of every Gaussian).
fn half_weights(r: usize, w: &[f64]) -> Result<Vec<f64>> {
    if (1..=r).any(|j| w[r - j] != w[r + j]) {
        return Err(Error::Unsupported(
            "gaussian_blur on CUDA takes symmetric weights only".into(),
        ));
    }
    Ok(w[r..].to_vec())
}

pub(super) fn gaussian_blur(
    dev: &Dev,
    ctx: &Ctx,
    _: Opts,
    real: bool,
    io: (u64, u64),
) -> Result<()> {
    let [_, _, h, wd] = dev.shape;
    let (r, w) = blur_setup(ctx)?;
    let half = half_weights(r, &w)?;
    let comp = if real { 1 } else { 2 };
    let n = dev.elems() * comp;
    let wt = dev.at(dev.lay.extra);
    let tmp = wt + (8 * half.len()).next_multiple_of(256) as u64;
    dev.l.upload(wt, &half)?;
    for (src, dst, along_h) in [(io.0, tmp, 0u32), (tmp, io.1, 1)] {
        let mut a = [
            Arg::P(src),
            Arg::P(dst),
            Arg::P(wt),
            Arg::U(r as u32),
            Arg::U(h as u32),
            Arg::U(wd as u32),
            Arg::U(comp as u32),
            Arg::U(along_h),
            Arg::L(n as u64),
        ];
        dev.run("cl_blur", n, &mut a)?;
    }
    Ok(())
}

pub(super) fn gaussian_blur_extra(call: &Call, _: Opts, _: &Launch, _: &WsCtx) -> Result<usize> {
    let [b, c, h, w] = call.shape;
    let r = weights(4.0 * call.theta + 1e-3).0;
    Ok((8 * (r + 1)).next_multiple_of(256) + 8 * b * c * h * w)
}
