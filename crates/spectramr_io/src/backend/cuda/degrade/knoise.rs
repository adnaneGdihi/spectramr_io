//! k-space noise on device batches (`kart.cu`): `antialias_rolloff` and `resolution_snr` from the
//! host plans `antialias_plan` and `resolution_plan`, the normals at the host's counters.

use crate::backend::cuda::degrade::kart::{Opts, rms, u};
use crate::backend::cuda::degrade::kplan::native_only;
use crate::backend::cuda::degrade::{Dev, Outcome};
use crate::backend::cuda::runtime::rt::Arg;
use crate::core::error::Result;
use crate::degrade::draws::Kind;
use crate::degrade::kspace::centred_freqs;
use crate::degrade::noise::normal_pair;
use crate::degrade::op::{OpSpec, bind};
use crate::degrade::{Ctx, windows};
/// k-space noise `sigma n` (times `unit` when given) on the host's k-space of `buf`, after the
/// Gaussian window of exponent scale `gc` when given.
fn knoise(dev: &Dev, ctx: &Ctx, buf: u64, sigma: u64, gc: Option<f32>, unit: f32) -> Result<()> {
    let [_, c, h, w] = dev.shape;
    let (re, im) = normal_pair(ctx, "re", "im")?;
    let (Some((st, Kind::Normal, stride, off_re)), Some((_, Kind::Normal, _, off_im))) =
        (re.counters(), im.counters())
    else {
        return Err(native_only());
    };
    let t = match gc {
        Some(_) => {
            let mut f = centred_freqs(h);
            f.extend(centred_freqs(w));
            dev.table(&f)?
        }
        None => 0,
    };
    let total = dev.elems();
    let mut a = [
        Arg::P(buf),
        Arg::P(t),
        Arg::P(sigma),
        u(c),
        u(h),
        u(w),
        Arg::L(total as u64),
        Arg::F(dev.ortho()),
        Arg::U(gc.is_some().into()),
        Arg::F(gc.unwrap_or(0.0)),
        Arg::F(unit),
        Arg::L(st.seed()),
        Arg::L(stride),
        Arg::L(off_re),
        Arg::L(off_im),
    ];
    dev.run("ka_knoise", total, &mut a)
}

/// `antialias_rolloff`: optional k-space noise, then the readout column gains on the image.
pub(super) fn antialias(dev: &Dev, ctx: &Ctx, opts: Opts, (x, out): (u64, u64)) -> Result<Outcome> {
    let o = bind(&windows::Antialias::SPEC, opts, windows::Antialias::read)?;
    let (re, _) = normal_pair(ctx, "re", "im")?;
    if re.counters().is_none() {
        return Err(native_only());
    }
    let Some((noise, gain)) = windows::antialias_plan(&o, ctx)? else {
        return Ok(Outcome::Identity);
    };
    let src = match noise {
        Some(ns) => {
            let buf = dev.at(dev.lay.buf);
            dev.fft(x, buf, false)?;
            let sigma = rms(dev, buf, ns, 1e-8)?;
            knoise(
                dev,
                ctx,
                buf,
                sigma,
                None,
                std::f64::consts::FRAC_1_SQRT_2 as f32,
            )?;
            dev.fft(buf, out, true)?;
            out
        }
        None => x,
    };
    match gain {
        Some(g) => {
            use crate::backend::cuda::degrade::kplan::run;
            use crate::degrade::kplan::{Domain, Factors, KPlan};
            use crate::degrade::kspace::Per;
            run(
                dev,
                KPlan::Mul(Factors::Real(g), Per::Column, Domain::Image),
                (src, out),
            )
        }
        None if noise.is_some() => Ok(Outcome::Computed),
        None => Ok(Outcome::Unchanged),
    }
}

/// `resolution_snr`: the Gaussian PSF window and k-space noise at the plan's SNR floor.
pub(super) fn resolution(
    dev: &Dev,
    ctx: &Ctx,
    opts: Opts,
    (x, out): (u64, u64),
) -> Result<Outcome> {
    let o = bind(
        &windows::ResolutionSnr::SPEC,
        opts,
        windows::ResolutionSnr::read,
    )?;
    let (re, _) = normal_pair(ctx, "re", "im")?;
    if re.counters().is_none() {
        return Err(native_only());
    }
    let Some((psf, (tf, den, root2))) = windows::resolution_plan(&o, ctx) else {
        return Ok(Outcome::Unchanged);
    };
    let b = dev.shape[0];
    let buf = dev.at(dev.lay.buf);
    dev.fft(x, buf, false)?;
    let sigma = rms(dev, buf, 1.0, 1e-8)?;
    let mut a = [Arg::P(sigma), u(b), Arg::F(tf), Arg::F(den), Arg::F(root2)];
    dev.run("ka_res_sigma", b, &mut a)?;
    knoise(dev, ctx, buf, sigma, psf.map(windows::gaussian_c), 0.0)?;
    dev.fft(buf, out, true)?;
    Ok(Outcome::Computed)
}
