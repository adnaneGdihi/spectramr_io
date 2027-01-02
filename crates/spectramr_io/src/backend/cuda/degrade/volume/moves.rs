//! The two volume axes that move signal along D on the device: `off_resonance_slice_shift`
//! (seeded field, peak, coverage or trilinear pull-back) and `spin_history` (per-shot states, the
//! forward cuFFT, the pick of each shot's lines, one inverse cuFFT).

use super::Vd;
use crate::backend::cuda::runtime::common::u;
use crate::backend::cuda::runtime::plan;
use crate::backend::cuda::runtime::rt::Arg;
use crate::core::error::Result;
use crate::degrade::volume::plan::{HistoryPlan, ShiftField, ShiftPlan};
use crate::degrade::volume::warp::steps_moves;

/// The seeded field of the modes in table 0 and its per-sample peak bits, from the three
/// normalised axes in the tables from `axes` on.
pub(super) fn seeded_field(vd: &Vd, axes: usize) -> Result<(u64, u64)> {
    let (t, to) = (&vd.tabs, (vd.at(vd.r.field), vd.at(vd.r.peak)));
    let from = (t[0], [t[axes], t[axes + 1], t[axes + 2]]);
    smooth(vd, vd.shape[0], from, to)?;
    Ok(to)
}

/// `n` smooth fields on `(D, H, W)` into `field` and their peaks (`n` words of bits), before the
/// division (`fields::smooth_from`), from the uniforms `modes` and the unit axes `(z, y, x)`.
pub(super) fn smooth(
    vd: &Vd,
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
    vd.run("vo_smooth", total, &mut a)
}

pub(super) fn shift(vd: &Vd, s: &ShiftPlan, (x, out): (u64, u64)) -> Result<()> {
    let [_, c, d, h, w] = vd.shape;
    let t = &vd.tabs;
    let (field, peak, kk) = match &s.field {
        ShiftField::Hz(_) => (t[0], 0u64, 0f32),
        ShiftField::Seeded { k, .. } => {
            let (field, pk) = seeded_field(vd, 4)?;
            (field, pk, *k)
        }
    };
    let (steps, moves) = steps_moves(d);
    let n = vd.n();
    let mut a = [
        Arg::P(x),
        Arg::P(out),
        Arg::P(field),
        Arg::P(peak),
        Arg::F(kk),
        Arg::F(s.ratio),
        Arg::F(s.bw),
        Arg::U(s.volume.into()),
        Arg::P(t[1]),
        Arg::P(t[2]),
        Arg::P(t[3]),
        Arg::F(steps),
        Arg::F(moves),
        u(c),
        u(d),
        u(h),
        u(w),
        Arg::L(n as u64),
    ];
    vd.run("vo_shift", n, &mut a)
}

pub(super) fn history(vd: &Vd, p: &HistoryPlan, (x, acc): (u64, u64)) -> Result<()> {
    let [b, c, d, h, w] = vd.shape;
    let n = vd.n();
    let t = &vd.tabs;
    let tmp = vd.at(vd.r.tmp);
    let work = (vd.at(vd.r.fft.0), vd.r.fft.1);
    let (dims, batch): (&[usize], usize) = if p.multislice {
        (&[h, w], b * c * d)
    } else {
        (&[d, h, w], b * c)
    };
    let fft = |src: u64, dst: u64, inverse: bool| {
        plan::fftn(&vd.l, vd.ordinal, dims, batch, (src, dst), work, inverse)
    };
    let (steps, moves) = steps_moves(d);
    let shift_d = u32::from(!p.multislice);
    for pass in 0..2u32 {
        for s in 0..p.n_shots {
            if p.multislice {
                let nd = (2 * p.max_hop as usize + 1) * d;
                let tab = if pass == 0 {
                    0
                } else {
                    t[3] + (4 * s * nd) as u64
                };
                let mut a = [
                    Arg::P(x),
                    Arg::P(tmp),
                    Arg::P(t[2]),
                    Arg::P(tab),
                    u(s),
                    u(p.n_shots),
                    Arg::U(p.max_hop as u32),
                    u(c),
                    u(d),
                    u(h),
                    u(w),
                    Arg::L(n as u64),
                ];
                vd.run("vo_hist_ms", n, &mut a)?;
            } else {
                let mut a = [
                    Arg::P(x),
                    Arg::P(tmp),
                    Arg::P(t[2]),
                    u(s),
                    u(p.n_shots),
                    Arg::U(pass),
                    Arg::F(p.inflow),
                    Arg::P(t[4]),
                    Arg::P(t[5]),
                    Arg::P(t[6]),
                    Arg::F(steps),
                    Arg::F(moves),
                    u(c),
                    u(d),
                    u(h),
                    u(w),
                    Arg::L(n as u64),
                ];
                vd.run("vo_hist_vol", n, &mut a)?;
            }
            fft(tmp, tmp, false)?;
            let mut a = [
                Arg::P(tmp),
                Arg::P(acc),
                Arg::P(t[0]),
                Arg::P(t[1]),
                u(s),
                Arg::U(pass),
                Arg::U(shift_d),
                u(d),
                u(h),
                u(w),
                Arg::L(n as u64),
            ];
            vd.run("vo_hist_pick", n, &mut a)?;
        }
    }
    fft(acc, tmp, true)?;
    let total: usize = dims.iter().product();
    let scale = (1.0 / total as f64) as f32;
    let mut a = [
        Arg::P(tmp),
        Arg::P(acc),
        Arg::F(scale),
        Arg::U(shift_d),
        u(d),
        u(h),
        u(w),
        Arg::L(n as u64),
    ];
    vd.run("vo_unshift", n, &mut a)
}
