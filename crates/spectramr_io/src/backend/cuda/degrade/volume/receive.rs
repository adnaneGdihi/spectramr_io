//! The receive chain on the device (`degrade::volume::receive`): the host's plan on the centred
//! k-space; `coil_dropout` selects the dead planes from the result. `correlated_coil_noise` is the
//! 2-D stage on the folded stack ([`super::noise::run_folded`]).

use super::Vd;
use super::noise::{centred, rms};
use crate::backend::cuda::degrade::kplan::native_only;
use crate::backend::cuda::degrade::{BLOCK, RBLK};
use crate::backend::cuda::runtime::common::u;
use crate::backend::cuda::runtime::rt::Arg;
use crate::core::error::{Error, Result};
use crate::degrade::volume::receive::{BurstPlan, ReceivePlan};

/// The plan's tables as 32-bit words.
pub(super) fn tables(plan: &ReceivePlan) -> Vec<Vec<u32>> {
    let words = |v: &[usize]| v.iter().map(|&s| s as u32).collect::<Vec<_>>();
    match plan {
        ReceivePlan::Clip(_) | ReceivePlan::Quantize(_) | ReceivePlan::Corr { .. } => Vec::new(),
        ReceivePlan::LineGain(g) => vec![super::bits(g)],
        ReceivePlan::Drop {
            dead, first, rank, ..
        } => vec![
            dead.iter()
                .map(|&d| f32::from(u8::from(d)).to_bits())
                .collect(),
            words(first),
            rank.clone(),
        ],
        ReceivePlan::Burst(p) => vec![p.rank.clone(), words(&p.starts)],
    }
}

/// `vo_parts` at each sample's peak `|Re|` or `|Im|` times (`div`: over) `f`.
fn parts(
    vd: &Vd,
    volume: bool,
    (f, div, mode): (f32, bool, u32),
    (x, out): (u64, u64),
) -> Result<()> {
    let [b, _, _, h, w] = vd.shape;
    let n = vd.n();
    let per = (n / b) as u64;
    centred(vd, volume, (x, out), false)?;
    let (part, v) = (vd.at(vd.r.part), vd.at(vd.r.peak));
    let mut a = [
        Arg::P(out),
        Arg::P(part),
        Arg::L(per),
        u(h),
        u(w),
        Arg::F(1.0),
        Arg::U(0),
        Arg::U(0),
    ];
    vd.l.run("ka_peak", (RBLK as u32, b as u32), BLOCK, &mut a)?;
    let mut a = [
        Arg::P(part),
        Arg::P(v),
        u(b),
        Arg::F(f32::MIN_POSITIVE),
        Arg::F(f),
        Arg::U(div.into()),
    ];
    vd.run("ka_peak_fin", b, &mut a)?;
    let mut a = [
        Arg::P(out),
        Arg::P(v),
        Arg::L(per),
        Arg::U(mode),
        Arg::L(n as u64),
    ];
    vd.run("vo_parts", n, &mut a)?;
    centred(vd, volume, (out, out), true)
}

fn drop(vd: &Vd, volume: bool, partial: bool, (x, out): (u64, u64)) -> Result<()> {
    let [_, c, d, h, w] = vd.shape;
    let n = vd.n();
    let t = &vd.tabs;
    if partial {
        centred(vd, volume, (x, out), false)?;
        let mut a = [
            Arg::P(out),
            Arg::P(t[0]),
            Arg::P(t[1]),
            Arg::P(t[2]),
            u(c),
            u(d * h),
            u(w),
            Arg::L(n as u64),
        ];
        vd.run("vo_linedrop", n, &mut a)?;
        centred(vd, volume, (out, out), true)?;
    }
    let mut a = [
        Arg::P(x),
        Arg::P(if partial { out } else { x }),
        Arg::P(out),
        Arg::P(t[0]),
        u(d * h * w),
        Arg::L(n as u64),
        Arg::U((!partial).into()),
    ];
    vd.run("ka_select", n, &mut a)
}

fn burst(vd: &Vd, volume: bool, p: &BurstPlan, (x, out): (u64, u64)) -> Result<()> {
    let (Some((seed, stride, off_re)), Some((_, _, off_im))) = p.draws else {
        return Err(native_only());
    };
    let [_, c, d, h, w] = vd.shape;
    let n = vd.n();
    centred(vd, volume, (x, out), false)?;
    let sigma = rms(vd, out, p.g, 1e-8)?;
    let mut a = [
        Arg::P(out),
        Arg::P(vd.tabs[0]),
        Arg::P(vd.tabs[1]),
        Arg::P(sigma),
        u(c),
        u(d * h),
        u(w),
        u(p.n_burst),
        u(p.span),
        Arg::F(std::f64::consts::FRAC_1_SQRT_2 as f32),
        Arg::L(seed),
        Arg::L(stride),
        Arg::L(off_re),
        Arg::L(off_im),
        Arg::L(n as u64),
    ];
    vd.run("vo_burst", n, &mut a)?;
    centred(vd, volume, (out, out), true)
}

pub(super) fn run(vd: &Vd, volume: bool, plan: &ReceivePlan, io: (u64, u64)) -> Result<()> {
    let [_, c, d, h, w] = vd.shape;
    let n = vd.n();
    match plan {
        &ReceivePlan::Clip(f) => parts(vd, volume, (f, false, 0), io),
        &ReceivePlan::Quantize(den) => parts(vd, volume, (den, true, 1), io),
        ReceivePlan::LineGain(_) => {
            let (x, out) = io;
            centred(vd, volume, (x, out), false)?;
            let mut a = [
                Arg::P(out),
                Arg::P(vd.tabs[0]),
                u(c),
                u(d * h),
                u(w),
                Arg::L(n as u64),
            ];
            vd.run("vo_linegain", n, &mut a)?;
            centred(vd, volume, (out, out), true)
        }
        &ReceivePlan::Drop { partial, .. } => drop(vd, volume, partial, io),
        ReceivePlan::Burst(p) => burst(vd, volume, p, io),
        ReceivePlan::Corr { .. } => Err(Error::Value("the folded axes run the 2-D stage".into())),
    }
}
