//! The body of `Sim2RankDegradationTransform` (`transforms::device::sim2rank`): the canonical
//! permute, one `backend::cuda::degrade::apply` per item on its slice of the canonical buffers
//! (stream-ordered, so the items reuse one degradation workspace), and the permute back.
//! Workspace: canonical input, canonical output, the per-call status `(D,)`, the degradation's.

use super::sim::Sim;
use super::{Buffers, Dev, SizeCtx, aligned, u};
use crate::backend::cuda::degrade as deg;
use crate::backend::cuda::runtime::rt::Arg;
use crate::core::dtype::DType;
use crate::core::error::Result;
use crate::degrade::inputs::InputShapes;
use crate::degrade::{Call as DegCall, Pool, pooled};
use crate::transforms::device::sim2rank::{OP_BASE, inputs, stage};
use crate::transforms::device::{Call, Plan, input};

/// `[b, c, w, h, d]`, whether the input is float32, and the canonical `(D, C, PE, RO)`.
fn dims(call: &Call) -> Result<([usize; 5], bool, [usize; 4])> {
    let x = input(call, "input")?;
    let s = &x.shape;
    let (b, c, w, h, d) = (s[0], s[1], s[2], s[3], s[4]);
    Ok(([b, c, w, h, d], x.dtype == DType::F32, [d, c, w, h]))
}

fn canon(pe_w: bool, [d, c, w, h]: [usize; 4]) -> [usize; 4] {
    if pe_w { [d, c, w, h] } else { [d, c, h, w] }
}

fn item_call<'a>(
    st: &'a crate::transforms::project::sim2rank::Sim2Rank,
    p: &Plan,
    k: usize,
    shape: [usize; 4],
) -> Result<DegCall<'a>> {
    Ok(DegCall {
        source: st.source,
        name: &st.axis,
        shape,
        theta: p.params[1 + 2 * k],
        master_seed: Some(p.params[2 + 2 * k] as i128),
        threads: 1,
        pool: pooled(st.source, &st.axis)?.then_some(Pool::Call),
        chain: &[],
    })
}

/// `(canonical bytes, degradation workspace bytes)`.
fn regions(p: &Plan, call: &Call, ord: i32) -> Result<(usize, usize)> {
    let st = stage(call)?;
    let ([b, ..], real, cd) = dims(call)?;
    let shape = canon(st.pe_w, cd);
    let n: usize = b * shape.iter().product::<usize>();
    let mut ws = 0;
    for k in 0..b {
        let shapes = InputShapes::from(&inputs(call, &st, k)?);
        let ws_ctx = deg::WsCtx {
            ordinal: ord,
            inputs: &shapes,
        };
        let lay = deg::workspace(&item_call(&st, p, k, shape)?, real, &ws_ctx, &st.options)?;
        ws = ws.max(lay.bytes);
    }
    Ok((aligned(n * if real { 4 } else { 8 }), ws))
}

pub(super) fn bytes(p: &Plan, call: &Call, ctx: &SizeCtx) -> Result<usize> {
    let (canon_bytes, ws) = regions(p, call, ctx.ordinal)?;
    let ([_, _, _, _, d], ..) = dims(call)?;
    Ok(2 * canon_bytes + aligned(4 * d) + ws)
}

pub(super) fn run(dev: &Dev, p: &Plan, call: &Call, bufs: &Buffers) -> Result<()> {
    let st = stage(call)?;
    let ([b, c, w, h, d], real, cd) = dims(call)?;
    let shape = canon(st.pe_w, cd);
    let (cb, ws) = regions(p, call, dev.ordinal)?;
    let (cin, cout, sd, wsp) = (
        dev.at(0),
        dev.at(cb),
        dev.at(2 * cb),
        dev.at(2 * cb + aligned(4 * d)),
    );
    let sim = Sim::new(dev.ordinal, dev.l.stream())?;
    let n = b * c * w * h * d;
    let esz = if real { 4 } else { 8 };
    dev.l.zero(bufs.status, 4 * b)?;
    if real {
        let mut a = [
            Arg::P(bufs.inputs[0]),
            Arg::P(bufs.status),
            Arg::L((n / b) as u64),
            Arg::L(n as u64),
        ];
        sim.run("s2_negative", n, &mut a)?;
    }
    let kernel = if real { "s2_canon4" } else { "s2_canon8" };
    let permute = |src: u64, dst: u64, back: bool| -> Result<()> {
        let mut a = [
            Arg::P(src),
            Arg::P(dst),
            u(c),
            u(w),
            u(h),
            u(d),
            Arg::U(st.pe_w.into()),
            Arg::U(back.into()),
            Arg::L(n as u64),
        ];
        sim.run(kernel, n, &mut a)
    };
    permute(bufs.inputs[0], cin, false)?;
    let checked = !deg::reasons(st.source, &st.axis).is_empty();
    let per = (n / b * esz) as u64;
    for k in 0..b {
        let dc = item_call(&st, p, k, shape)?;
        let at = k as u64 * per;
        let bf = deg::Buffers {
            x: cin + at,
            out: cout + at,
            workspace: (wsp, ws),
            status: if checked { sd } else { 0 },
            record: (0, 0, 0),
        };
        deg::apply(
            &dc,
            real,
            (dev.ordinal, dev.l.stream()),
            bf,
            &st.options,
            &inputs(call, &st, k)?,
        )?;
        if checked {
            let mut a = [
                Arg::P(sd),
                u(d),
                Arg::P(bufs.status),
                u(k),
                Arg::U(OP_BASE as u32),
            ];
            sim.0.run("s2_fold", (1, 1), 1, &mut a)?;
        }
    }
    permute(cout, bufs.outputs[0], true)
}
