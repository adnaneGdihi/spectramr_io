//! Stages whose description and body are written but not yet registered, reached only in
//! parity builds through the same checks as `apply` (`subject::launch`). Each arm leaves when
//! its stage joins `SUBJECT` and `OPS`.

use super::launch::launch;
use super::{Buffers, Bytes, Run, SizeCtx};
use crate::core::error::{Error, Result};
use crate::transforms::device::{Call, Plan};

type Piece = (fn(&Call) -> Result<Plan>, Bytes, Run);

fn piece(name: &str) -> Result<Piece> {
    Err(Error::Value(format!("{name} is not an unregistered piece")))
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
