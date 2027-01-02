//! D64 `gfactor_noise` and D65 `pi_residual_aliasing` on device batches (`sense.cu`,
//! `sense_pi.cu`) from the host's setups (`degrade::sense::gfactor_setup`, `sense_pi::pi_setup`):
//! the coil maps (seeded on the device from the host's lobes, or the `coil_maps` input uploaded
//! in float64), `Psi^-1` from `coil_covariance`, the float64 SENSE solve per aliased set, the noise
//! or residual. A singular solve, where the host raises, writes status code 1 for its item
//! ([`super::reasons`]). Workspace: lobes, axes and `Psi^-1`, the maps, then each op's planes.

use crate::backend::cuda::degrade::WsCtx;
use crate::backend::cuda::degrade::kart::{Opts, u};
use crate::backend::cuda::degrade::levels::{Levels, signal_levels};
use crate::backend::cuda::degrade::noise::normal;
use crate::backend::cuda::degrade::sense_solve::{Solve, scratch, solve};
use crate::backend::cuda::degrade::{Call, Dev, Outcome};
use crate::backend::cuda::runtime::common::aligned;
use crate::backend::cuda::runtime::rt::{Arg, Launch};
use crate::coils::maps_seeded::lobe;
use crate::core::error::Result;
use crate::degrade::Ctx;
use crate::degrade::grid::unit_axis;
use crate::degrade::noise::normal_pair;
use crate::degrade::op::{OpSpec, bind};
use crate::degrade::sense::{GfactorNoise, Grid, Setup, gfactor_setup};
use crate::degrade::sense_pi::{PiResidualAliasing, pi_setup};
use crate::kernels::alloc;

const GF: &str = "gfactor_noise";
const PI: &str = "pi_residual_aliasing";

/// `(lobes + axes + Psi^-1, maps)` bytes for `c` coils, shared by both ops (maps sized for
/// float64 input).
fn common([b, c, h, w]: [usize; 4]) -> [usize; 2] {
    [
        aligned(32 * b * c) + aligned(4 * (h + w)) + aligned(8 * c * c),
        aligned(16 * b * c * h * w),
    ]
}

/// Where [`maps`] left the maps: `(pointer, float64, one per sample)`, and `Psi^-1` (0: none).
struct Maps {
    at: u64,
    dbl: u32,
    mb: u32,
    psi: u64,
}

/// D64's coil count as the host's `gfactor_setup` takes it: `coil_maps`' channels, else
/// `n_coils` (default 8); never the image's channels.
fn gf_coils(o: Option<&GfactorNoise>, ws: &WsCtx) -> usize {
    match ws.inputs.get("coil_maps") {
        Some(m) => m.shape.get(1).copied().unwrap_or(0),
        None => o.and_then(|o| o.n_coils).unwrap_or(8),
    }
}

pub(super) fn gf_extra(call: &Call, opts: Opts, _: &Launch, ws: &WsCtx) -> Result<usize> {
    let [b, c, h, w] = call.shape;
    let o = bind(&GfactorNoise::SPEC, opts, GfactorNoise::read).ok();
    let k = gf_coils(o.as_ref(), ws);
    let maps = alloc::elems(&[b, k, h, w, 16], GF, "n_coils")?;
    alloc::elems(&[k, k, 8], GF, "n_coils")?;
    super::dev::fits(ws.ordinal, maps, GF, "n_coils")?;
    let [t, m] = common([b, k, h, w]);
    let s = o.map_or(0, |o| scratch(Solve::Gfactor, call, k, &o.acceleration, GF));
    Ok(t + m + aligned(4 * b * h * w) + Levels::new(0, b, b * c).bytes + s)
}

pub(super) fn pi_extra(call: &Call, opts: Opts, _: &Launch, _: &WsCtx) -> Result<usize> {
    let [t, m] = common(call.shape);
    let o = bind(&PiResidualAliasing::SPEC, opts, PiResidualAliasing::read).ok();
    let c = call.shape[1];
    let s = o.map_or(0, |o| scratch(Solve::Unfold, call, c, &o.acceleration, PI));
    Ok(t + m + pi_planes(call.shape) + s)
}

/// D65's modes, field, peaks and residual bytes, after the maps.
fn pi_planes([b, c, h, w]: [usize; 4]) -> usize {
    aligned(64 * b * c) + aligned(4 * b * c * h * w) + aligned(4 * b * c) + aligned(8 * b * h * w)
}

/// The seeded maps' lobes, 8 values a coil (`sn_maps`'s `lobe`), sample-major.
pub(super) fn lobes(setup: &Setup) -> Vec<f32> {
    let c = setup.coils;
    let u = setup.drawn().0.chunks(8).enumerate();
    u.flat_map(|(i, u)| {
        let l = lobe(i % c, c, u);
        let ([a, b, d], [e, f, g]) = (l.centre, l.tilt);
        [a, b, d, l.width, e, f, g, l.phi0]
    })
    .collect()
}

/// The `setup.coils` maps of every sample into `maps`, tables at `tab`: the `coil_maps` input in
/// float64, else the seeded maps (complex64, unit RSS); `Psi^-1` when `coil_covariance` is given.
fn maps(dev: &Dev, setup: &Setup, (tab, maps): (u64, u64)) -> Result<Maps> {
    let [b, _, h, w] = dev.shape;
    let c = setup.coils;
    let ax = tab + aligned(32 * b * c) as u64;
    let pt = ax + aligned(4 * (h + w)) as u64;
    let psi = match &setup.psi_inv {
        Some(p) => {
            dev.l.upload(pt, p)?;
            pt
        }
        None => 0,
    };
    if let Some((v, batch)) = setup.given() {
        dev.l.upload(maps, v)?;
        let mb = u32::from(batch != 1);
        return Ok(Maps {
            at: maps,
            dbl: 1,
            mb,
            psi,
        });
    }
    let [_, ys, xs] = setup.drawn().1;
    dev.l.upload(tab, &lobes(setup))?;
    dev.l.upload(ax, ys)?;
    dev.l.upload(ax + 4 * h as u64, xs)?;
    let n = b * c * h * w;
    let mut a = [
        Arg::P(tab),
        Arg::P(ax),
        Arg::P(ax + 4 * h as u64),
        Arg::P(maps),
        Arg::L(n as u64),
        u(h),
        u(w),
    ];
    dev.run("sn_maps", n, &mut a)?;
    let mut a = [Arg::P(maps), u(b), u(c), u(h * w)];
    dev.run("sn_rss", b * h * w, &mut a)?;
    Ok(Maps {
        at: maps,
        dbl: 0,
        mb: 1,
        psi,
    })
}

/// D64 on complex `(x, out)`.
pub(super) fn gfactor(dev: &Dev, ctx: &Ctx, opts: Opts, (x, out): (u64, u64)) -> Result<Outcome> {
    let o = bind(&GfactorNoise::SPEC, opts, GfactorNoise::read)?;
    let Some((setup, scale)) = gfactor_setup(&o, ctx, &Grid::of_slice(ctx, GF)?)? else {
        return Ok(Outcome::Identity);
    };
    let [b, c, h, w] = dev.shape;
    let k = setup.coils;
    let [tb, mb] = common([b, k, h, w]);
    let base = dev.lay.extra;
    let (tab, mp) = (dev.at(base), dev.at(base + tb));
    let g = dev.at(base + tb + mb);
    let m = maps(dev, &setup, (tab, mp))?;
    let (r, sets) = (setup.plan.size(), setup.plan.sets());
    let a = [
        Arg::P(m.at),
        Arg::U(m.dbl),
        Arg::U(m.mb),
        Arg::P(m.psi),
        Arg::P(g),
        Arg::P(dev.status),
        u(b),
        u(k),
        u(h),
        u(w),
        u(r),
        u(sets),
    ];
    let lb = base + tb + mb + aligned(4 * b * h * w);
    let lv = Levels::new(lb, b, b * c);
    let scr = dev.at(lb + lv.bytes);
    solve(
        &dev.l,
        (Solve::Gfactor, "sn_gfactor"),
        (k, r, b * sets * w),
        scr,
        &a,
    )?;
    signal_levels(dev, &lv, x, dev.at(dev.lay.buf), scale)?;
    let (re, im) = normal_pair(ctx, "re", "im")?;
    let (seed, stride, off_re) = normal(&re)?;
    let off_im = normal(&im)?.2;
    let root = (r as f64 / 2.0).sqrt() as f32;
    let n = dev.elems();
    let mut a = [
        Arg::P(x),
        Arg::P(out),
        Arg::P(dev.at(lv.lam)),
        Arg::P(g),
        Arg::L(n as u64),
        Arg::L((c * h * w) as u64),
        u(h * w),
        Arg::F(root),
        Arg::L(seed),
        Arg::L(stride),
        Arg::L(off_re),
        Arg::L(off_im),
    ];
    dev.run("sn_noise", n, &mut a)?;
    Ok(Outcome::Computed)
}

/// D65 on complex `(x, out)`.
pub(super) fn pi_residual(
    dev: &Dev,
    ctx: &Ctx,
    opts: Opts,
    (x, out): (u64, u64),
) -> Result<Outcome> {
    let o = bind(&PiResidualAliasing::SPEC, opts, PiResidualAliasing::read)?;
    let Some((setup, eps, amp)) = pi_setup(&o, ctx, &Grid::of_slice(ctx, PI)?)? else {
        return Ok(Outcome::Identity);
    };
    let [b, c, h, w] = dev.shape;
    let [tb, mb] = common(dev.shape);
    let base = dev.lay.extra;
    let (tab, mp) = (dev.at(base), dev.at(base + tb));
    let mut at = base + tb + mb;
    let mut take = |bytes: usize| {
        let o = dev.at(at);
        at += aligned(bytes);
        o
    };
    let (modes, field, top, dm) = (
        take(64 * b * c),
        take(4 * b * c * h * w),
        take(4 * b * c),
        take(8 * b * h * w),
    );
    let mm = maps(dev, &setup, (tab, mp))?;
    let two_pi = (2.0 * std::f64::consts::PI) as f32;
    let mut m = Vec::with_capacity(16 * b * c);
    for s in 0..b {
        for r in eps[16 * c * s..][..16 * c].chunks(4) {
            m.extend([0, 1, 2].map(|k| (2.0 * r[k] - 1.0) * 1.5f32));
            m.push(two_pi * r[3]);
        }
    }
    dev.l.upload(modes, &m)?;
    let (ys, xs) = (unit_axis(h), unit_axis(w));
    let ax = tab + aligned(32 * b * c) as u64;
    dev.l.upload(ax, &ys)?;
    dev.l.upload(ax + 4 * h as u64, &xs)?;
    let n = dev.elems();
    let mut a = [
        Arg::P(modes),
        Arg::P(ax),
        Arg::P(ax + 4 * h as u64),
        Arg::P(field),
        Arg::L(n as u64),
        u(h),
        u(w),
    ];
    dev.run("sn_field", n, &mut a)?;
    let mut a = [Arg::P(field), Arg::P(top), u(h * w)];
    dev.l.run("sn_peak", ((b * c) as u32, 1), 256, &mut a)?;
    let (r, sets) = (setup.plan.size(), setup.plan.sets());
    let a = [
        Arg::P(mm.at),
        Arg::U(mm.dbl),
        Arg::U(mm.mb),
        Arg::P(mm.psi),
        Arg::P(field),
        Arg::P(top),
        Arg::P(x),
        Arg::P(dm),
        Arg::P(dev.status),
        u(b),
        u(c),
        u(h),
        u(w),
        u(r),
        u(sets),
        Arg::F(amp),
    ];
    let scr = dev.at(base + tb + mb + pi_planes(dev.shape));
    solve(
        &dev.l,
        (Solve::Unfold, "sn_unfold"),
        (c, r, b * sets * w),
        scr,
        &a,
    )?;
    let mut a = [
        Arg::P(x),
        Arg::P(out),
        Arg::P(mm.at),
        Arg::U(mm.dbl),
        Arg::U(mm.mb),
        Arg::P(dm),
        Arg::L(n as u64),
        u(c),
        u(h * w),
    ];
    dev.run("sn_piadd", n, &mut a)?;
    Ok(Outcome::Computed)
}
