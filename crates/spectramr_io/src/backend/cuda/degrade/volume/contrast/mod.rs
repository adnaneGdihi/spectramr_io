//! The transmit, contrast and parallel-imaging volume axes (`degrade::volume::contrast`) on the
//! device. Each runs the slice stage's bodies (`phys::{transmit, prep, contrast}`, the noise and
//! sum kernels of `sense.cu`) on the `(B, C, D H, W)` view of the volume, whose planes are whole
//! volumes, with the fields, maps and SENSE solves that need `(z, y, x)` from
//! `volume_contrast.cu`. The five axes that keep a real input's sign run on it unlifted.
//!
//! Workspace: one region, laid out by the axis ([`bytes`]).

mod sense;

use super::{Vd, sequence};
use crate::backend::cuda::degrade::phys::maps::affine;
use crate::backend::cuda::degrade::phys::regions::{Tables, Ws};
use crate::backend::cuda::degrade::phys::{Io, Ph, contrast, prep, transmit};
use crate::backend::cuda::degrade::{BLOCK, Dev, Layout};
use crate::backend::cuda::runtime::common::{grid_checked, u};
use crate::backend::cuda::runtime::rt::{Arg, Launch, Module};
use crate::core::error::Result;
use crate::degrade::transmit_signal::Signal;
use crate::degrade::volume::contrast::{ContrastPlan, Kappa};
use crate::degrade::volume::fields::axis;

pub(in crate::backend::cuda) static CONTRAST: Module = Module {
    name: "degrade_volume_contrast.cu",
    source: concat!(
        include_str!("../../../runtime/rng.cu"),
        include_str!("../../../runtime/fconst.cuh"),
        include_str!("../../../runtime/powpos.cu"),
        include_str!("../../../runtime/sincos.cu"),
        include_str!("../../../runtime/sense_normal.cuh"),
        include_str!("../../volume_contrast.cu"),
    ),
    kernels: &[
        "vc_b1_shape",
        "vc_dielectric",
        "vc_maps",
        "vc_gfactor",
        "vc_gfactor_g",
        "vc_unfold",
        "vc_unfold_g",
    ],
};

/// The `(B, C, D H, W)` view.
fn view([b, c, d, h, w]: [usize; 5]) -> [usize; 4] {
    [b, c, d * h, w]
}

/// Bytes of `p`'s region.
pub(super) fn bytes(p: &ContrastPlan, shape: [usize; 5], ordinal: i32) -> Result<usize> {
    let ([b, _, d, h, w], v) = (shape, view(shape));
    Ok(match p {
        ContrastPlan::Same => 0,
        ContrastPlan::Transmit { kappa, .. } => match kappa {
            Kappa::Given(k) => 4 * k.len(),
            _ => Ws::new(v, b).bytes,
        },
        ContrastPlan::FatSat(_) => prep::fat_ws(v).bytes,
        ContrastPlan::Inversion(s) => prep::recovery_bytes(s.t1.len()),
        ContrastPlan::Field(s) => field_regions(s.bm * s.cm, shape, ordinal)?.bytes,
        ContrastPlan::Gfactor(g) => sense::Regions::gfactor(&g.setup, [b, d, h, w], shape[1]).bytes,
        ContrastPlan::Residual(r) => sense::Regions::residual(&r.setup, [b, d, h, w]).bytes,
    })
}

fn field_regions(
    maps: usize,
    [b, _, d, h, w]: [usize; 5],
    ordinal: i32,
) -> Result<contrast::Regions> {
    contrast::regions((b, maps * d * h * w), (h, w), &[2 * maps * d], ordinal)
}

/// The slice stage's view of the volume, `extra` the axis's region.
fn stage(vd: &Vd) -> Result<Dev> {
    let dev = sequence::level_dev(vd)?;
    Ok(Dev {
        shape: view(vd.shape),
        lay: Layout {
            extra: vd.r.tmp,
            extra_bytes: vd.r.tmp_bytes,
            ..dev.lay
        },
        status: vd.status,
        ..dev
    })
}

/// A launch context of [`CONTRAST`] on the call's stream.
fn launch(vd: &Vd) -> Result<Launch> {
    Launch::new(&CONTRAST, vd.ordinal, vd.stream)
}

/// `n` unit-peak smooth fields on `(D, H, W)` into `field` (`fields::smooth_from`), from the
/// uniforms and the unit axes `(z, y, x)` at `modes` and `axes`; `peak` holds `n` words.
fn smooth(
    vd: &Vd,
    ph: &Ph,
    n: usize,
    (modes, axes): (u64, [u64; 3]),
    (field, peak): (u64, u64),
) -> Result<()> {
    let [_, _, d, h, w] = vd.shape;
    let total = n * d * h * w;
    vd.l.zero(peak, 4 * n)?;
    let mut a = [
        Arg::P(modes),
        Arg::P(axes[0]),
        Arg::P(axes[1]),
        Arg::P(axes[2]),
        u(d),
        u(h),
        u(w),
        Arg::L(total as u64),
        Arg::P(field),
        Arg::P(peak),
    ];
    vd.run("vo_smooth", total, &mut a)?;
    over_peak(ph, n, d * h * w, (field, peak), f32::MIN_POSITIVE)
}

/// Each of the `n` fields of `vol` values over its peak, floored at `floor`.
fn over_peak(ph: &Ph, n: usize, vol: usize, (field, peak): (u64, u64), floor: f32) -> Result<()> {
    let mut a = [
        Arg::P(field),
        Arg::P(peak),
        u(n),
        Arg::L(vol as u64),
        Arg::F(floor),
    ];
    ph.run("ph_div_peak", n * vol, &mut a)
}

/// The unit axes of `(D, H, W)` packed into `t`, as float offsets.
fn push_axes(t: &mut Tables, axes: [&[f32]; 3]) -> [usize; 3] {
    axes.map(|a| t.push(a))
}

pub(super) fn run(vd: &Vd, p: &ContrastPlan, (x, out): (u64, u64)) -> Result<()> {
    let [_, _, d, h, w] = vd.shape;
    let io = Io {
        x,
        out,
        real: vd.real,
    };
    let dev = &stage(vd)?;
    match p {
        ContrastPlan::Same => vd.l.copy(out, x, vd.n() * if vd.real { 4 } else { 8 }),
        ContrastPlan::Transmit { signal, kappa } => scale(vd, dev, io, signal, kappa),
        ContrastPlan::Inversion(s) => {
            let ph = Ph::new(dev)?;
            prep::recovery(&ph, s, ph.at(0), io)
        }
        ContrastPlan::FatSat(s) => {
            let (ph, ws) = (Ph::new(dev)?, prep::fat_ws(dev.shape));
            let mut t = Tables::new();
            let unit = [d, h, w].map(axis);
            let ax = push_axes(&mut t, unit.each_ref().map(Vec::as_slice));
            let (ub, uf) = (t.push(&s.u_b0), t.push(&s.u_fat));
            let base = t.upload(&ph, &ws)?;
            let at = |o: usize| base + 4 * o as u64;
            let b = vd.shape[0];
            prep::residual_fat(&ph, &ws, s, io, |fat, dst| {
                let modes = at(if fat { uf } else { ub });
                smooth(vd, &ph, b, (modes, ax.map(at)), (dst, ph.at(ws.peak2(b))))
            })
        }
        ContrastPlan::Field(s) => {
            let g = field_regions(s.bm * s.cm, vd.shape, vd.ordinal)?;
            contrast::reweight(dev, &g, s, h, io)
        }
        ContrastPlan::Gfactor(g) => sense::gfactor(vd, dev, g, (x, out)),
        ContrastPlan::Residual(r) => sense::residual(vd, dev, r, (x, out)),
    }
}

/// The signal ratio of a B1+ map times `x`.
fn scale(vd: &Vd, dev: &Dev, io: Io, signal: &Signal, kappa: &Kappa) -> Result<()> {
    let [b, _, d, h, w] = vd.shape;
    let (ph, vol) = (Ph::new(dev)?, d * h * w);
    if let Kappa::Given(k) = kappa {
        return transmit::given_apply(&ph, io, ph.at(0), k, signal);
    }
    let ws = Ws::new(dev.shape, b);
    let mut t = Tables::new();
    let l = launch(vd)?;
    let f = ph.at(ws.field);
    let planes = match kappa {
        Kappa::Given(_) => unreachable!("returned above"),
        Kappa::Bright { modes, axes, peak } => {
            let unit = [d, h, w].map(axis);
            let ua = push_axes(&mut t, unit.each_ref().map(Vec::as_slice));
            let fa = push_axes(&mut t, axes.each_ref().map(Vec::as_slice));
            let un = t.push(modes);
            let base = t.upload(&ph, &ws)?;
            let at = |o: usize| base + 4 * o as u64;
            let pk = ph.at(ws.peak2(b));
            smooth(vd, &ph, b, (at(un), ua.map(at)), (f, pk))?;
            vd.l.zero(pk, 4 * b)?;
            let mut a = [
                Arg::P(f),
                u(b),
                u(d),
                u(h),
                u(w),
                Arg::P(at(fa[0])),
                Arg::P(at(fa[1])),
                Arg::P(at(fa[2])),
                Arg::F((1.0 - 0.7f64) as f32),
                Arg::P(pk),
            ];
            l.run("vc_b1_shape", grid_checked(b * vol)?, BLOCK, &mut a)?;
            over_peak(&ph, b, vol, (f, pk), 1e-12)?;
            affine(&ph, f, b * vol, 1.0, 1.0, *peak)?;
            b
        }
        &Kappa::Standing {
            ref axes,
            amp,
            lambda,
        } => {
            let ax = push_axes(&mut t, axes.each_ref().map(Vec::as_slice));
            let base = t.upload(&ph, &ws)?;
            let at = |o: usize| base + 4 * o as u64;
            let mut a = [
                Arg::P(f),
                u(d),
                u(h),
                u(w),
                Arg::P(at(ax[0])),
                Arg::P(at(ax[1])),
                Arg::P(at(ax[2])),
                Arg::F(amp),
                Arg::F(lambda),
            ];
            l.run("vc_dielectric", grid_checked(vol)?, BLOCK, &mut a)?;
            1
        }
    };
    let theta = vd.theta as f32;
    transmit::calibrate_apply(&ph, &ws, io, f, planes, theta, signal).map(|_| ())
}
