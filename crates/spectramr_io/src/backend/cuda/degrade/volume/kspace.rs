//! The 3-D k-space mask and window axes (`volume::kspace`) on the device: the host's mask, phase
//! or threshold table on the centred 3-D k-space between two cuFFT passes, `vd_undersamp`'s draws
//! generated here from the host's counters, and `iq_ghost` in the image.

use super::Vd;
use super::noise::centred;
use crate::backend::cuda::degrade::kplan::native_only;
use crate::backend::cuda::degrade::{BLOCK, RBLK};
use crate::backend::cuda::runtime::common::u;
use crate::backend::cuda::runtime::rt::Arg;
use crate::core::error::Result;
use crate::degrade::volume::kspace::KspacePlan;

pub(super) fn run(vd: &Vd, p: &KspacePlan, (x, out): (u64, u64)) -> Result<()> {
    let [b, c, d, h, w] = vd.shape;
    let m = d * h * w;
    let n = vd.n();
    if let &KspacePlan::Ghost { dc, iq } = p {
        return ghost(vd, (dc, iq), (x, out));
    }
    centred(vd, true, (x, out), false)?;
    match p {
        &KspacePlan::Mul { samples, width, .. } => {
            let mut a = [
                Arg::P(out),
                Arg::P(vd.tabs[0]),
                u(c),
                u(samples),
                u(d * h),
                u(w),
                u(width),
                Arg::L(n as u64),
            ];
            vd.run("vo_kmul", n, &mut a)?;
        }
        KspacePlan::Phase(_) => {
            let mut a = [
                Arg::P(out),
                Arg::P(vd.tabs[0]),
                u(c),
                u(d * h),
                u(w),
                Arg::L(n as u64),
            ];
            vd.run("vo_kphase", n, &mut a)?;
        }
        &KspacePlan::Bernoulli { draws, .. } => {
            let Some((seed, stride, off)) = draws else {
                return Err(native_only());
            };
            let mut a = [
                Arg::P(out),
                Arg::P(vd.tabs[0]),
                u(b),
                u(c),
                Arg::L(m as u64),
                Arg::L(stride),
                Arg::L(off),
                Arg::L(seed),
                Arg::L(n as u64),
            ];
            vd.run("vo_kkeep", n, &mut a)?;
        }
        KspacePlan::Ghost { .. } => unreachable!("handled above"),
    }
    centred(vd, true, (out, out), true)
}

/// The mirror ghost, the per-sample peak `|y|` and the centre DC.
fn ghost(vd: &Vd, (dc, iq): (f32, f32), (x, out): (u64, u64)) -> Result<()> {
    let [b, c, d, h, w] = vd.shape;
    let n = vd.n();
    let mut a = [
        Arg::P(x),
        Arg::P(out),
        u(d),
        u(h),
        u(w),
        Arg::F(iq),
        Arg::L(n as u64),
    ];
    vd.run("vo_mirror", n, &mut a)?;
    let (part, peak) = (vd.at(vd.r.part), vd.at(vd.r.peak));
    let per = (n / b) as u64;
    // `ka_peak` in the image: mode 1 is |z|, the scale and plane extents are unused.
    let mut a = [
        Arg::P(out),
        Arg::P(part),
        Arg::L(per),
        u(h),
        u(w),
        Arg::F(1.0),
        Arg::U(1),
        Arg::U(0),
    ];
    vd.l.run("ka_peak", (RBLK as u32, b as u32), BLOCK, &mut a)?;
    let mut a = [
        Arg::P(part),
        Arg::P(peak),
        u(b),
        Arg::F(0.0),
        Arg::F(1.0),
        Arg::U(0),
    ];
    vd.run("ka_peak_fin", b, &mut a)?;
    let centre = (d / 2) * h * w + (h / 2) * w + w / 2;
    let mut a = [
        Arg::P(out),
        Arg::P(peak),
        u(b * c),
        u(c),
        Arg::L((d * h * w) as u64),
        Arg::L(centre as u64),
        Arg::F(dc),
    ];
    vd.run("vo_centre", b * c, &mut a)
}
