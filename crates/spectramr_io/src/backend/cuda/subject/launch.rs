//! The one launch path of a planned Subject call (`apply`, and `apply_piece` in parity
//! builds): the caller's buffers checked against the plan, the body (an `OPS` row, else the
//! single-output transform), then the status fold.

use super::{Buffers, Dev, MODULE, Plan, Run, single, single_call, status};
use crate::backend::cuda::runtime::rt::Launch;
use crate::core::error::{Error, Result};
use crate::transforms::device::Call;

pub(super) fn launch(
    call: &Call,
    (ordinal, stream): (i32, u64),
    bufs: &Buffers,
    (p, need): (&Plan, usize),
    body: Option<Run>,
) -> Result<()> {
    if bufs.workspace.1 < need {
        return Err(Error::Value(format!(
            "workspace of {} bytes, the call needs {need}",
            bufs.workspace.1
        )));
    }
    if bufs.inputs.len() != p.reads.len() || bufs.outputs.len() != p.outputs.len() {
        return Err(Error::Value(format!(
            "{}: {} inputs and {} outputs for a plan of {} and {}",
            call.name,
            bufs.inputs.len(),
            bufs.outputs.len(),
            p.reads.len(),
            p.outputs.len()
        )));
    }
    if p.status && bufs.status == 0 {
        return Err(Error::Value(format!(
            "{} writes a status vector",
            call.name
        )));
    }
    super::check::buffers(p, call, (ordinal, stream), bufs)?;
    // A SUBJECT row has an OPS body; anything else is the degenerate single-output case.
    if let Some(run) = body {
        let dev = Dev {
            l: Launch::new(&MODULE, ordinal, stream)?,
            ws: bufs.workspace.0,
            ordinal,
        };
        run(&dev, p, call, bufs)?;
    } else {
        let c = single_call(call)?;
        single::apply(
            &c.call(),
            (ordinal, stream),
            bufs.inputs[0],
            bufs.outputs[0],
            bufs.workspace,
        )?;
    }
    fold(p, call, (ordinal, stream), bufs)
}

/// Fold the call's status into the device record (`backend::cuda::status`).
fn fold(p: &Plan, call: &Call, at: (i32, u64), bufs: &Buffers) -> Result<()> {
    if !p.status {
        return Ok(());
    }
    let n = call.items.len();
    status::fold(at, (bufs.status, bufs.aux(n)), n, bufs.record)
}
