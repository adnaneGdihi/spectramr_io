//! D16 `chemical_shift` on the device, on the lifted complex batch: the host's checks and the
//! readout ramp per column (`chemical::chemical_setup`). A scalar fat fraction is one complex
//! factor per column through the stage's k-space multiplier; a `fat_fraction_map` splits the
//! image (`x (1 - f)` into `out`, `x f` into the stage's scratch), takes the fat part through
//! k-space with the ramp and adds it back. Extra workspace: the broadcast map (`4 B C H W`).

use crate::backend::cuda::degrade::WsCtx;
use crate::backend::cuda::runtime::rt::{Arg, Launch};
use crate::core::error::Result;
use crate::degrade::chemical::{ChemicalShift, chemical_setup, water_fat};
use crate::degrade::kplan::{Domain, Factors, KPlan};
use crate::degrade::kspace::Per;
use crate::degrade::op::{OpSpec, bind};
use crate::degrade::{Call, Ctx};

use super::super::kplan;
use super::{Dev, Opts, Outcome, Ph, u};

pub(super) fn extra(call: &Call, _: Opts, _: &Launch, _: &WsCtx) -> Result<usize> {
    Ok(4 * call.shape.iter().product::<usize>())
}

pub(super) fn run(dev: &Dev, ctx: &Ctx, opts: Opts, io: (u64, u64)) -> Result<Outcome> {
    run_with(
        dev,
        ctx,
        &bind(&ChemicalShift::SPEC, opts, ChemicalShift::read)?,
        io,
    )
}

pub(super) fn run_with(
    dev: &Dev,
    ctx: &Ctx,
    o: &ChemicalShift,
    (x, out): (u64, u64),
) -> Result<Outcome> {
    let (ramp, ff, water) = chemical_setup(o, ctx)?;
    let Some(a) = ctx.inputs.get("fat_fraction_map") else {
        let m = Factors::Complex(water_fat(&ramp, ff, water));
        return kplan::run(dev, KPlan::Mul(m, Per::Column, Domain::Always), (x, out));
    };
    let f = a.broadcast("chemical_shift", ctx.shape)?;
    let [_, _, h, w] = dev.shape;
    let n = dev.elems();
    let ph = Ph::new(dev)?;
    let (fm, fat) = (ph.at(0), dev.at(dev.lay.buf));
    dev.l.upload(fm, &f)?;
    let t = dev.table(&ramp.iter().flat_map(|z| [z.re, z.im]).collect::<Vec<_>>())?;
    let total = Arg::L(n as u64);
    let mut a = [Arg::P(x), Arg::P(out), Arg::P(fat), Arg::P(fm), total];
    ph.run("ch_split", n, &mut a)?;
    dev.fft(fat, fat, false)?;
    let s = (1.0 / (h * w) as f64) as f32;
    let mut a = [
        Arg::P(fat),
        Arg::P(t),
        u(w),
        Arg::L((h * w) as u64),
        total,
        Arg::F(s),
    ];
    ph.run("ch_col", n, &mut a)?;
    dev.fft(fat, fat, true)?;
    ph.run("ch_add", n, &mut [Arg::P(out), Arg::P(fat), total])?;
    Ok(Outcome::Written)
}
