//! The body of `_ResampleToReferenceTransform`: the crop/pad gather of the one key, then the
//! reference's affine copied over the key's.

use super::{Buffers, Dev, SizeCtx, crop_pad};
use crate::core::error::Result;
use crate::transforms::device::{Call, Plan};

pub(super) fn bytes(p: &Plan, call: &Call, ctx: &SizeCtx) -> Result<usize> {
    crop_pad::bytes(p, call, ctx)
}

pub(super) fn run(dev: &Dev, p: &Plan, call: &Call, bufs: &Buffers) -> Result<()> {
    let mut g = p.clone();
    g.reads.truncate(1);
    g.outputs.truncate(1);
    let sub = Buffers {
        inputs: &bufs.inputs[..1],
        outputs: &bufs.outputs[..1],
        status: 0,
        record: (0, 0, 0),
        workspace: bufs.workspace,
        extents: None,
    };
    crop_pad::run(dev, &g, call, &sub)?;
    if let (Some(&from), Some(&to)) = (bufs.inputs.get(1), bufs.outputs.get(1)) {
        let b = p.outputs[1].shape[0];
        dev.l.copy(to, from, 128 * b)?;
    }
    Ok(())
}
