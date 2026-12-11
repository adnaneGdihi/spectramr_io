//! The device bodies: each takes the host plan its host kernel takes (`rigid_plan`, `corr_plan`,
//! the `*_window` factors), so what an op computes has one owner, and enqueues its transforms.

use crate::backend::cuda::degrade::{Call, Dev, Outcome, RBLK};
use crate::backend::cuda::runtime::plan;
use crate::backend::cuda::runtime::rt::{Arg, Launch};
use crate::core::error::{Error, Result};
use crate::core::meta::Meta;
use crate::degrade::coils::{CorrPlan, CorrelatedCoilNoise, corr_plan};
use crate::degrade::draws::Kind;
use crate::degrade::factor::Window;
use crate::degrade::kspace::{Per, centred_freqs};
use crate::degrade::op::{OpSpec, bind};
use crate::degrade::warp::{RigidMotion, RigidPlan, affine_base, rigid_plan};
use crate::degrade::windows::{self as win, Apodization, Gibbs, SlicePve, T2star, ZeroFill};
use crate::degrade::{Applied, Ctx};

type Opts<'a> = &'a [(String, Meta)];

fn u(v: usize) -> Arg {
    Arg::U(v as u32)
}

/// Work area of the rotation path's row FFT (`b c h` transforms of length `w`).
pub(super) fn rigid_extra(call: &Call, _: Opts, l: &Launch, ord: i32) -> Result<usize> {
    let [b, c, h, w] = call.shape;
    Ok(plan::work_bytes_n(l, ord, &[w], b * c * h).unwrap_or(0))
}

/// D6 `rigid_motion`: with rotation, `st_rigid_cols` takes each run of lines' column DFT from
/// its pose rendered on the fly, and one row FFT completes them; without, one 2-D FFT. The
/// lines are then gathered with their translation ramp, and the inverse runs in place.
pub(super) fn rigid(dev: &Dev, ctx: &Ctx, opts: Opts, io: (u64, u64)) -> Result<Outcome> {
    rigid_with(
        dev,
        ctx,
        &bind(&RigidMotion::SPEC, opts, RigidMotion::read)?,
        0.1,
        io,
    )
}

/// [`rigid`] with bound options and `max_rotation`'s default scale (the twin's `motion`).
pub(super) fn rigid_with(
    dev: &Dev,
    ctx: &Ctx,
    o: &RigidMotion,
    rotation_scale: f64,
    (x, out): (u64, u64),
) -> Result<Outcome> {
    let Some(RigidPlan {
        d,
        per,
        mt,
        mr,
        rotate,
        lines,
    }) = rigid_plan(o, ctx, rotation_scale)?
    else {
        return Ok(Outcome::Unchanged);
    };
    let [b, c, h, w] = dev.shape;
    let np = h.min(8);
    let mut tab = affine_base(w);
    tab.extend(affine_base(h));
    tab.extend(centred_freqs(w));
    tab.extend(centred_freqs(h));
    for s in 0..b {
        for p in 0..np {
            let a = d[s * per + 2 * h + p] * mr;
            tab.extend([a.cos(), a.sin()]);
        }
    }
    tab.extend(&d);
    let mut runs = Vec::new();
    if rotate {
        // `lines` is non-decreasing, so each pose owns one run of lines.
        let mut r0 = 0;
        while r0 < h {
            let p = lines[r0];
            let r1 = r0 + lines[r0..].iter().take_while(|&&q| q == p).count();
            runs.extend([r0 as f32, r1 as f32, p as f32]);
            r0 = r1;
        }
    }
    tab.resize(tab.len().next_multiple_of(2), 0.0);
    let tw_at = tab.len();
    for j in 0..h {
        let a = std::f64::consts::TAU * j as f64 / h as f64;
        tab.extend([a.cos() as f32, -a.sin() as f32]);
    }
    let runs_at = tab.len();
    tab.extend(&runs);
    let t = dev.table(&tab)?;
    let buf = dev.at(dev.lay.buf);
    // Both orthonormal scales fold into the gather; the inverse then runs in place on `out`.
    let s = dev.ortho() * dev.ortho();
    let gather = |r0: usize, r1: usize| -> Result<()> {
        let mut a = [
            Arg::P(buf),
            Arg::P(out),
            Arg::P(t),
            u(b),
            u(c),
            u(h),
            u(w),
            u(np),
            u(per),
            u(r0),
            u(r1),
            Arg::F(mt),
            Arg::F(s),
            Arg::U(rotate.into()),
        ];
        dev.run("st_rigid_gather", b * c * (r1 - r0) * w, &mut a)
    };
    if rotate {
        let tiles = w.div_ceil(32);
        let mut a = [
            Arg::P(x),
            Arg::P(buf),
            Arg::P(t),
            Arg::P(t + 4 * tw_at as u64),
            Arg::P(t + 4 * runs_at as u64),
            u(c),
            u(h),
            u(w),
            u(np),
        ];
        let grid = u32::try_from(b * c * tiles)
            .map_err(|_| Error::Unsupported(format!("{} column tiles", b * c * tiles)))?;
        dev.l.run(
            "st_rigid_cols",
            (grid, (runs.len() / 3) as u32),
            128,
            &mut a,
        )?;
        let ws = (dev.at(dev.lay.extra), dev.lay.extra_bytes);
        plan::fftn(&dev.l, dev.ordinal, &[w], b * c * h, (buf, buf), ws, false)?;
    } else {
        dev.fft(x, buf, false)?;
    }
    gather(0, h)?;
    dev.fft(out, out, true)?;
    Ok(Outcome::Written)
}

/// D44 `correlated_coil_noise` as `x + ifft2c(sigma L w)`: the per-sample RMS of `x` (the k-space
/// RMS, `ifft2c` being unitary; fixed-order float64 partials), the coil-mixed white field drawn on
/// the device in FFT order, one inverse FFT, shifted back as it is added.
pub(super) fn corr(dev: &Dev, ctx: &Ctx, opts: Opts, (x, out): (u64, u64)) -> Result<Outcome> {
    let o = bind(&CorrelatedCoilNoise::SPEC, opts, CorrelatedCoilNoise::read)?;
    let Some(CorrPlan { l, g, re, im }) = corr_plan(&o, ctx)? else {
        return Ok(Outcome::Identity);
    };
    let [b, c, h, w] = dev.shape;
    if c > 64 {
        return Err(Error::Unsupported(format!(
            "correlated_coil_noise on CUDA mixes at most 64 coils, got {c}"
        )));
    }
    let (Some((st, Kind::Normal, stride, off_re)), Some((_, Kind::Normal, _, off_im))) =
        (re.counters(), im.counters())
    else {
        return Err(Error::Unsupported(
            "the CUDA stage draws natively; injected draws are degrade_into's".into(),
        ));
    };
    let buf = dev.at(dev.lay.buf);
    let (part, sigma) = (dev.at(dev.lay.part), dev.at(dev.lay.sigma));
    let per = c * h * w;
    let mut a = [Arg::P(x), Arg::P(part), Arg::L(per as u64), Arg::F(1.0)];
    dev.l.run(
        "st_sumsq",
        (RBLK as u32, b as u32),
        crate::backend::cuda::degrade::BLOCK,
        &mut a,
    )?;
    let mut a = [
        Arg::P(part),
        Arg::P(sigma),
        u(b),
        Arg::D(per as f64),
        Arg::F(g),
        Arg::F(1e-8),
    ];
    dev.run("st_sigma", b, &mut a)?;
    let lt: Vec<f32> = l.iter().flat_map(|z| [z.re, z.im]).collect();
    let t = dev.table(&lt)?;
    let unit = std::f64::consts::FRAC_1_SQRT_2 as f32;
    let mut a = [
        Arg::P(buf),
        Arg::P(t),
        Arg::P(sigma),
        u(b),
        u(c),
        u(h),
        u(w),
        Arg::L(st.seed()),
        Arg::L(stride),
        Arg::L(off_re),
        Arg::L(off_im),
        Arg::F(unit),
    ];
    dev.run("st_corr_noise", b * h * w, &mut a)?;
    dev.fft(buf, buf, true)?;
    let n = dev.elems();
    let mut a = [
        Arg::P(x),
        Arg::P(buf),
        Arg::P(out),
        u(h),
        u(w),
        Arg::L(n as u64),
        Arg::F(dev.ortho()),
    ];
    dev.run("st_add_shifted", n, &mut a)?;
    Ok(Outcome::Written)
}

/// A k-space window as `ifft(fft(x) ifftshift(m))`: the centring shifts cancel around a
/// pointwise multiply, so there is no permute pass; both orthonormal scales fold into `st_window`.
pub(super) fn window(dev: &Dev, wnd: Window, (x, out): (u64, u64)) -> Result<Outcome> {
    if wnd.all_one() {
        return Ok(Outcome::Unchanged);
    }
    let (m, per) = match wnd {
        Window::Skip(Applied::Done) => return Ok(Outcome::Unchanged),
        Window::Skip(Applied::Identity) => return Ok(Outcome::Identity),
        Window::Mul(m, per) => (m, per),
    };
    let [b, c, h, w] = dev.shape;
    let (code, n) = match per {
        Per::Line => (0, h),
        Per::Point => (1, h * w),
        Per::Column => (2, w),
    };
    if m.len() != n && m.len() != b * n {
        return Err(Error::Value(format!(
            "a window of {} factors for {n} per sample of {b}",
            m.len()
        )));
    }
    let t = dev.table(&m)?;
    let buf = dev.at(dev.lay.buf);
    dev.fft(x, buf, false)?;
    let total = dev.elems();
    let s = (1.0 / (h * w) as f64) as f32;
    let mut a = [
        Arg::P(buf),
        Arg::P(t),
        u(h),
        u(w),
        Arg::L(total as u64),
        u(code),
        Arg::U((m.len() == b * n && b > 1).into()),
        u(c),
        Arg::F(s),
    ];
    dev.run("st_window", total, &mut a)?;
    dev.fft(buf, out, true)?;
    Ok(Outcome::Written)
}

/// Window ops: bind the options, take the host factor, run [`window`].
macro_rules! windows {
    ($( $f:ident($t:ty) = $w:path ),* $(,)?) => {$(
        pub(super) fn $f(dev: &Dev, ctx: &Ctx, opts: Opts, io: (u64, u64)) -> Result<Outcome> {
            let o = bind(&<$t>::SPEC, opts, <$t>::read)?;
            window(dev, $w(&o, ctx)?, io)
        }
    )*};
}
windows!(
    gibbs(Gibbs) = win::gibbs_window,
    apodization(Apodization) = win::apodization_window,
    zero_fill(ZeroFill) = win::zero_fill_window,
    t2star(T2star) = win::t2star_window,
    slice_pve(SlicePve) = win::slice_pve_window,
);
