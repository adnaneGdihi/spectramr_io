//! The body of `Sim2RankDegradationTransform` (`transforms::device::sim2rank`): one slice
//! degradation per item (`degrade_items`) at the item's planned `(θ, master)`.

use super::degrade_items::{self, Item, Kernel, dims};
use super::{Buffers, Dev, SizeCtx};
use crate::core::error::Result;
use crate::degrade::{Call as DegCall, Inputs, Pool, pooled};
use crate::transforms::device::sim2rank::{inputs, stage};
use crate::transforms::device::{Call, Plan};
use crate::transforms::project::degrade_layout::Layout;
use crate::transforms::project::sim2rank::Sim2Rank;

fn layout(st: &Sim2Rank) -> Layout {
    Layout {
        pe_w: st.pe_w,
        volume: false,
    }
}

fn given(call: &Call, st: &Sim2Rank) -> Result<Vec<Inputs>> {
    (0..call.items.len()).map(|k| inputs(call, st, k)).collect()
}

fn items<'a>(
    call: &Call,
    st: &'a Sim2Rank,
    p: &Plan,
    given: &'a [Inputs],
) -> Result<Vec<Item<'a>>> {
    let ([_, c, w, h, d], _) = dims(call)?;
    let pool = pooled(st.source, &st.axis)?.then_some(Pool::Call);
    let one = |(k, inputs)| Item {
        kernel: Kernel::Slices(DegCall {
            source: st.source,
            name: &st.axis,
            shape: layout(st).shape([c, w, h, d]),
            theta: p.params[1 + 2 * k],
            master_seed: Some(p.params[2 + 2 * k] as i128),
            threads: 1,
            pool,
            chain: &[],
        }),
        options: &st.options,
        inputs,
    };
    Ok(given.iter().enumerate().map(one).collect())
}

pub(super) fn bytes(p: &Plan, call: &Call, ctx: &SizeCtx) -> Result<usize> {
    let st = stage(call)?;
    let given = given(call, &st)?;
    degrade_items::bytes(call, &items(call, &st, p, &given)?, ctx.ordinal)
}

pub(super) fn run(dev: &Dev, p: &Plan, call: &Call, bufs: &Buffers) -> Result<()> {
    let st = stage(call)?;
    let given = given(call, &st)?;
    degrade_items::run(dev, call, bufs, layout(&st), &items(call, &st, p, &given)?)
}
