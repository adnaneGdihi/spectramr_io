//! One degradation per batch item, for the stages that run them: the image permuted to the
//! canonical layout (`project::degrade_layout`), one device call per item on its part of the
//! canonical buffers (stream-ordered, so the items reuse one workspace), and the permute back.
//! Workspace: canonical input, canonical output, the per-call status `(D,)`, the largest call's.

use super::sim::Sim;
use super::{Buffers, Dev, aligned, u};
use crate::backend::cuda::degrade as deg;
use crate::backend::cuda::runtime::rt::Arg;
use crate::core::dtype::DType;
use crate::core::error::Result;
use crate::core::meta::Meta;
use crate::degrade::inputs::InputShapes;
use crate::degrade::volume::VolumeCall;
use crate::degrade::{Call as DegCall, Inputs};
use crate::transforms::device::sim2rank::OP_BASE;
use crate::transforms::device::{Call, input};
use crate::transforms::project::degrade_layout::Layout;

pub(super) enum Kernel<'a> {
    Slices(DegCall<'a>),
    Volume(VolumeCall<'a>),
}

/// One item's kernel call, with its options and inputs.
pub(super) struct Item<'a> {
    pub kernel: Kernel<'a>,
    pub options: &'a [(String, Meta)],
    pub inputs: &'a Inputs,
}

impl Item<'_> {
    fn bytes(&self, real: bool, ordinal: i32) -> Result<usize> {
        match &self.kernel {
            Kernel::Slices(c) => {
                let shapes = InputShapes::from(self.inputs);
                let ws = deg::WsCtx {
                    ordinal,
                    inputs: &shapes,
                };
                Ok(deg::workspace(c, real, &ws, self.options)?.bytes)
            }
            Kernel::Volume(c) => deg::volume_workspace(c, real, ordinal, self.options, self.inputs),
        }
    }

    /// Whether the call writes status codes.
    fn checked(&self) -> bool {
        match &self.kernel {
            Kernel::Slices(c) => !deg::reasons(c.source, c.name).is_empty(),
            Kernel::Volume(_) => false,
        }
    }
}

/// `[b, c, w, h, d]` of the call's image and whether it is float32.
pub(super) fn dims(call: &Call) -> Result<([usize; 5], bool)> {
    let x = input(call, call.image)?;
    let s = &x.shape;
    Ok(([s[0], s[1], s[2], s[3], s[4]], x.dtype == DType::F32))
}

/// `(canonical bytes, degradation workspace bytes)`.
fn regions(call: &Call, items: &[Item<'_>], ordinal: i32) -> Result<(usize, usize)> {
    let (n, real) = dims(call)?;
    let mut ws = 0;
    for i in items {
        ws = ws.max(i.bytes(real, ordinal)?);
    }
    let bytes = n.iter().product::<usize>() * if real { 4 } else { 8 };
    Ok((aligned(bytes), ws))
}

pub(super) fn bytes(call: &Call, items: &[Item<'_>], ordinal: i32) -> Result<usize> {
    let (canon, ws) = regions(call, items, ordinal)?;
    let ([.., d], _) = dims(call)?;
    Ok(2 * canon + aligned(4 * d) + ws)
}

pub(super) fn run(
    dev: &Dev,
    call: &Call,
    bufs: &Buffers,
    layout: Layout,
    items: &[Item<'_>],
) -> Result<()> {
    let ([b, c, w, h, d], real) = dims(call)?;
    let (cb, ws) = regions(call, items, dev.ordinal)?;
    let (cin, cout, sd, wsp) = (
        dev.at(0),
        dev.at(cb),
        dev.at(2 * cb),
        dev.at(2 * cb + aligned(4 * d)),
    );
    let sim = Sim::new(dev.ordinal, dev.l.stream())?;
    let n = b * c * w * h * d;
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
    // A volume keeps its coils outermost, as if each were an item of one coil.
    let coils = if layout.volume { 1 } else { c };
    let permute = |src: u64, dst: u64, back: bool| -> Result<()> {
        let mut a = [
            Arg::P(src),
            Arg::P(dst),
            u(coils),
            u(w),
            u(h),
            u(d),
            Arg::U(layout.pe_w.into()),
            Arg::U(back.into()),
            Arg::L(n as u64),
        ];
        sim.run(kernel, n, &mut a)
    };
    permute(bufs.inputs[0], cin, false)?;
    let per = (n / b * if real { 4 } else { 8 }) as u64;
    for (k, item) in items.iter().enumerate() {
        let at = k as u64 * per;
        let on = (dev.ordinal, dev.l.stream());
        match &item.kernel {
            Kernel::Volume(v) => {
                let at = (cin + at, cout + at, (wsp, ws));
                deg::apply_volume(v, real, on, at, item.options, item.inputs)?;
            }
            Kernel::Slices(s) => {
                let bf = deg::Buffers {
                    x: cin + at,
                    out: cout + at,
                    workspace: (wsp, ws),
                    status: if item.checked() { sd } else { 0 },
                    record: (0, 0, 0),
                };
                deg::apply(s, real, on, bf, item.options, item.inputs)?;
            }
        }
        if item.checked() {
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
