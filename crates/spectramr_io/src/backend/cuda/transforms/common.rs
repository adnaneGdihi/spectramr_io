//! What every device op reads its items with: the stage's own `Spec` and build, the table
//! alignment, the stage-level flags the items must share and the `u32` kernel argument.

use crate::backend::cuda::transforms::Call;
use crate::core::error::{Error, Result};
use crate::core::meta::Meta;
use crate::transforms::stage::StageSpec;

/// Item `k`'s stage, built from its options through the stage's own `Spec` (an absent
/// `include`/`exclude` is `None`: the device item is the selected image).
pub(super) fn built<S: StageSpec>(call: &Call, k: usize) -> Result<S> {
    build_opts(call.items[k].clone())
}

/// `S` from one item's options (the description module's reader, the one owner).
pub(super) fn build_opts<S: StageSpec>(o: Vec<(String, Meta)>) -> Result<S> {
    crate::transforms::device::build(o)
}

/// One item's stage options.
pub(super) type Opts = Vec<(String, Meta)>;

pub(super) use crate::backend::cuda::runtime::common::aligned;

/// One flag per item that every item agrees on (a stage-level option).
pub(super) fn same<T: PartialEq + Copy + std::fmt::Debug>(v: &[T], what: &str) -> Result<T> {
    match v.split_first() {
        Some((f, rest)) if rest.iter().all(|x| x == f) => Ok(*f),
        _ => Err(Error::Value(format!(
            "the items of one device call must share {what}, got {v:?}"
        ))),
    }
}

pub(super) use crate::backend::cuda::runtime::common::u;

/// The caller's buffers against the call before anything is enqueued: the workspace holds the
/// layout's bytes, and each address lies in one allocation on the call's device holding what the
/// call reads or writes (`x`/`out` by `call.dtypes`, the status cells when given).
pub(super) fn buffers(
    l: &crate::backend::cuda::runtime::rt::Launch,
    call: &Call,
    (x, out): (u64, u64),
    ((ws, ws_bytes), need): ((u64, usize), usize),
    status: u64,
) -> Result<()> {
    if ws_bytes < need {
        return Err(Error::Value(format!(
            "workspace of {ws_bytes} bytes, the call needs {need}"
        )));
    }
    let n = call.shape.iter().product::<usize>();
    l.check_extent(x, n * call.dtypes.0.size(), "x")?;
    l.check_extent(out, n * call.dtypes.1.size(), "out")?;
    l.check_extent(ws, ws_bytes, "workspace")?;
    if status != 0 {
        let b = call.shape[0];
        l.check_extent(status, 8 * b.div_ceil(2) + 16 * b, "status")?;
    }
    Ok(())
}
