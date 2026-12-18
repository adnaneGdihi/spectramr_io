//! The body of `GraphEncodingTransform` (`transforms::device::graph`): the coordinate and int
//! tables uploaded, the subsample order drawn on the device for every (item, slice) at once
//! (`ge_draw`, `ge_order`), one gather launch. No host loop over items and no sync.

use super::{Buffers, Dev, SizeCtx, aligned};
use crate::backend::cuda::runtime::common::u;
use crate::backend::cuda::runtime::rt::Arg;
use crate::core::error::{Error, Result};
use crate::transforms::device::{Call, Plan, batch};

/// Plan params, and the workspace offsets after the tables: `first` `(chains, n)`, the steps
/// below `keep` `(chains, keep)`, the rejection flags `(chains,)`, the order `(chains, keep)`.
struct Layout {
    v: [usize; 9],
    first: usize,
    jlow: usize,
    flag: usize,
    idx: usize,
    end: usize,
}

fn layout(p: &Plan, b: usize) -> Result<Layout> {
    let v: [usize; 9] = p
        .params
        .iter()
        .map(|&x| x as usize)
        .collect::<Vec<_>>()
        .try_into()
        .map_err(|_| Error::Value("malformed GraphEncoding plan".into()))?;
    let [_, _, h, w, d, keep, permuted, _, _] = v;
    let on = permuted == 1;
    let (chains, n, keep) = (b * d, if on { h * w } else { 0 }, if on { keep } else { 0 });
    let first = aligned(p.tables.len());
    let jlow = first + aligned(4 * chains * n);
    let flag = jlow + aligned(4 * chains * keep);
    let idx = flag + aligned(4 * chains);
    let end = idx + aligned(4 * chains * keep);
    Ok(Layout {
        v,
        first,
        jlow,
        flag,
        idx,
        end,
    })
}

pub(super) fn bytes(p: &Plan, call: &Call, _: &SizeCtx) -> Result<usize> {
    if p.outputs.is_empty() {
        return Ok(0);
    }
    Ok(layout(p, batch(call)?)?.end)
}

pub(super) fn run(dev: &Dev, p: &Plan, call: &Call, bufs: &Buffers) -> Result<()> {
    if p.outputs.is_empty() {
        return Ok(());
    }
    let b = batch(call)?;
    let lay = layout(p, b)?;
    let [code, c, h, w, d, keep, permuted, ints_at, seeds_at] = lay.v;
    dev.l.upload(dev.at(0), &p.tables)?;
    for (i, o) in bufs.outputs[1..].iter().enumerate() {
        dev.l
            .upload(*o, &p.tables[ints_at + 8 * b * i..][..8 * b])?;
    }
    if permuted == 1 {
        let (chains, n) = (b * d, h * w);
        dev.l.zero(dev.at(lay.first), 4 * chains * n)?;
        dev.l.zero(dev.at(lay.flag), 4 * chains)?;
        let total = chains * (n - 1);
        let ptrs = [seeds_at, lay.first, lay.jlow, lay.flag].map(|o| Arg::P(dev.at(o)));
        let mut a = [
            ptrs[0],
            ptrs[1],
            ptrs[2],
            ptrs[3],
            u(d),
            u(n),
            u(keep),
            Arg::L(total as u64),
        ];
        dev.run("ge_draw", total, &mut a)?;
        let blocks = u32::try_from(chains)
            .map_err(|_| Error::Unsupported(format!("{chains} graph chains exceed one launch")))?;
        let idx = Arg::P(dev.at(lay.idx));
        let mut a = [ptrs[0], ptrs[1], ptrs[2], ptrs[3], idx, u(d), u(n), u(keep)];
        dev.l.run("ge_order", (blocks.max(1), 1), 256, &mut a)?;
    }
    let total = b * d * keep * 5;
    let mut a = [
        Arg::P(bufs.inputs[0]),
        Arg::P(bufs.outputs[0]),
        Arg::P(dev.at(0)),
        Arg::P(dev.at(lay.idx)),
        u(c),
        u(h),
        u(w),
        u(d),
        u(keep),
        u(permuted),
        Arg::L(total as u64),
    ];
    dev.run(&format!("ge_nodes_{code}"), total, &mut a)
}
