//! `magic_angle` on the device (`volume_collagen.cu`): the anatomy support, its running row totals,
//! the patches and the modulation. The patch count depends on the image, so the kernels read it from
//! a device buffer.

use super::field_maps::Grid;
use crate::backend::cuda::runtime::common::u;
use crate::backend::cuda::runtime::rt::Arg;
use crate::core::error::Result;
use crate::degrade::volume::field_maps::collagen::{CollagenPlan, MAX_PATCHES};

/// The threads of `vg_scan`'s block (`VG_T`).
const SCAN: u32 = 1024;

/// The bytes of the six scratch regions: the support, its peak and count, the row totals, the patch
/// counts and the patches.
pub(super) fn regions([b, _, d, h, w]: [usize; 5]) -> Vec<usize> {
    let patches = 24 * b * MAX_PATCHES;
    vec![
        4 * b * d * h * w,
        4 * b,
        4 * b,
        8 * b * d * h,
        4 * b,
        patches,
    ]
}

pub(super) fn run(g: &Grid, p: &CollagenPlan) -> Result<()> {
    let vd = g.vd;
    let [b, c, d, h, w] = vd.shape;
    let [sup, peak, cnt, tot, np, pt] = g.at[..] else {
        unreachable!("regions lists six")
    };
    let [ax, wv, picks, radii, mask] = vd.tabs[..] else {
        unreachable!("tables lists five")
    };
    let (vol, m, rows) = (Arg::L((d * h * w) as u64), Arg::L(g.m as u64), d * h);
    vd.l.zero(peak, 4 * b)?;
    vd.l.zero(cnt, 4 * b)?;
    let mut a = [g.io[0], u(c), vol, m, Arg::P(sup), Arg::P(peak)];
    vd.run("vg_mag", g.m, &mut a)?;
    let mut a = [Arg::P(sup), Arg::P(peak), vol, m, Arg::P(cnt)];
    vd.run("vg_bits", g.m, &mut a)?;
    let (mask, per) = match &p.mask {
        Some(f) => (mask, u32::from(f.len() == g.m)),
        None => (0, 0),
    };
    let mut a = [Arg::P(sup), Arg::P(cnt), Arg::P(mask), Arg::U(per), vol, m];
    vd.run("vg_fill", g.m, &mut a)?;
    let mut a = [Arg::P(sup), u(w), Arg::L((b * rows) as u64), Arg::P(tot)];
    vd.run("vg_rows", b * rows, &mut a)?;
    let slots = u(MAX_PATCHES);
    let mut a = [
        Arg::P(tot),
        Arg::L(rows as u64),
        vol,
        Arg::D(p.cover),
        Arg::D(p.fov),
        Arg::D(p.patch),
        slots,
        Arg::P(np),
    ];
    vd.l.run("vg_scan", (b as u32, 1), SCAN, &mut a)?;
    let mut a = [tot, sup, picks, radii, np, ax].map(Arg::P).to_vec();
    a.extend([u(b), slots, u(d), u(h), u(w), Arg::P(pt)]);
    vd.run("vg_patch", b * MAX_PATCHES, &mut a)?;
    let mut head = [sup, pt, np, wv, ax].map(Arg::P).to_vec();
    head.extend(p.t2.map(Arg::F));
    head.push(slots);
    g.factor("vg_modulate", &head)
}
