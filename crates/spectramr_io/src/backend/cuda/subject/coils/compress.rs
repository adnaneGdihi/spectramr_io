//! The body of `SVDCoilCompressionOnInput` (`transforms::device::compress`): the Gram leaves (a
//! thread per lane), their in-order sum, one basis block per (item, slice), one mixing thread per
//! output. Workspace: the leaves, the Gram matrices, the eigh scratch (used above `CC_SN` coils)
//! and the mixing matrices, all complex float64.

use super::super::{Buffers, Dev, SizeCtx, aligned};
use super::{Coils, u};
use crate::backend::cuda::runtime::rt::Arg;
use crate::core::dtype::DType;
use crate::core::error::Result;
use crate::transforms::device::{Call, Plan, batch, input};

use crate::backend::cuda::runtime::common::BLOCK;
const LEAF: usize = 2048;
/// compress.cu's `CC_BT`: the threads of one basis block.
const BASIS_THREADS: u32 = 32;

struct Dims {
    b: usize,
    c: usize,
    k: usize,
    width: usize,
    leaves: usize,
    hw: usize,
    s: usize,
}

fn dims(p: &Plan, call: &Call) -> Result<Dims> {
    let width = p.params[6] as usize;
    Ok(Dims {
        b: batch(call)?,
        c: p.params[0] as usize,
        k: p.params[1] as usize,
        width,
        leaves: width.div_ceil(LEAF).max(1),
        hw: p.params[7] as usize,
        s: p.params[8] as usize,
    })
}

/// `[leaves, gram, scratch, mix]` byte sizes.
fn sizes(g: &Dims) -> [usize; 4] {
    let mats = g.b * g.s;
    let pairs = g.c * (g.c + 1) / 2;
    [
        aligned(mats * g.leaves * pairs * 16),
        aligned(mats * g.c * g.c * 16),
        aligned(mats * (2 * g.c * g.c + 7 * g.c + 8) * 16),
        aligned(mats * g.k * g.c * 16),
    ]
}

pub(in super::super) fn bytes(p: &Plan, call: &Call, _: &SizeCtx) -> Result<usize> {
    if p.reads.is_empty() {
        return Ok(0);
    }
    Ok(sizes(&dims(p, call)?).iter().sum())
}

pub(in super::super) fn run(dev: &Dev, p: &Plan, call: &Call, bufs: &Buffers) -> Result<()> {
    if p.reads.is_empty() {
        return Ok(());
    }
    let co = Coils::new(dev)?;
    let g = dims(p, call)?;
    let [a, gm, sc, _] = sizes(&g);
    let (leaves, gram, scratch, mix) = (dev.at(0), dev.at(a), dev.at(a + gm), dev.at(a + gm + sc));
    let (single, pairs) = (p.params[3] == 1.0, p.params[4] as u32);
    let fit = bufs.inputs[p.params[9] as usize];
    let f = if single { "f4" } else { "f8" };
    let mats = g.b * g.s;
    let pn = g.c * (g.c + 1) / 2;
    let mut args = [
        Arg::P(fit),
        Arg::U(pairs),
        u(g.b),
        u(g.c),
        Arg::L(g.hw as u64),
        u(g.s),
        Arg::L(p.params[5] as u64),
        Arg::L(g.width as u64),
        u(g.leaves),
        Arg::P(leaves),
    ];
    co.run(
        &format!("cc_leaf_{f}"),
        mats * pn * g.leaves * 4,
        BLOCK,
        &mut args,
    )?;
    let mut args = [
        Arg::P(leaves),
        Arg::P(gram),
        Arg::L(mats as u64),
        u(g.c),
        u(g.leaves),
        Arg::D(g.width as f64),
    ];
    co.run("cc_gram", mats * pn, BLOCK, &mut args)?;
    co.l.zero(bufs.status, 4 * g.b)?;
    let mut args = [
        Arg::P(gram),
        Arg::L(mats as u64),
        u(g.c),
        u(g.k),
        Arg::U(p.params[2] as u32),
        Arg::U(u32::from(single)),
        u(g.s),
        Arg::P(scratch),
        Arg::P(mix),
        Arg::P(bufs.status),
    ];
    co.run(
        "cc_basis",
        mats * BASIS_THREADS as usize,
        BASIS_THREADS,
        &mut args,
    )?;
    for j in 0..bufs.outputs.len() {
        let t = input(call, &p.reads[j])?;
        let name = if matches!(t.dtype, DType::F32 | DType::C64) {
            "cc_mix_f4"
        } else {
            "cc_mix_f8"
        };
        let hw = t.shape[2] * t.shape[3]; // the image's own grid, not the fit image's
        let mut args = [
            Arg::P(bufs.inputs[j]),
            Arg::P(bufs.outputs[j]),
            Arg::P(mix),
            Arg::U(pairs),
            u(g.b),
            u(g.c),
            u(g.k),
            Arg::L(hw as u64),
            u(g.s),
        ];
        co.run(name, g.b * g.k * hw * g.s, BLOCK, &mut args)?;
    }
    Ok(())
}
