//! Stages whose description and body are written but not yet registered, reached only in
//! parity builds through the same checks as `apply` (`subject::launch`). Each arm leaves when
//! its stage joins `SUBJECT` and `OPS`.

use super::launch::launch;
use super::{Buffers, Bytes, Run, SizeCtx, resample};
use crate::core::error::{Error, Result};
use crate::transforms::device::{self, Call, Plan};

type Piece = (fn(&Call) -> Result<Plan>, Bytes, Run);

fn piece(name: &str) -> Result<Piece> {
    match name {
        "Resample" => Ok((device::resample::describe, resample::bytes, resample::run)),
        "Resize" => Ok((device::resize::describe, resample::bytes, resample::run)),
        _ => Err(Error::Value(format!("{name} is not an unregistered piece"))),
    }
}

/// [`plan`] of an unregistered piece.
pub fn plan_piece(call: &Call, ordinal: i32) -> Result<(Plan, usize)> {
    let (describe, bytes, _) = piece(call.name)?;
    let p = describe(call)?;
    let n = bytes(&p, call, &SizeCtx { ordinal })?;
    Ok((p, n))
}

/// [`apply`] of an unregistered piece.
pub fn apply_piece(call: &Call, at: (i32, u64), bufs: &Buffers) -> Result<()> {
    let (p, need) = plan_piece(call, at.0)?;
    launch(call, at, bufs, (&p, need), Some(piece(call.name)?.2))
}
