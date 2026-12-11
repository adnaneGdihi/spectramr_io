//! What every device op reads its items with: the stage's own `Spec` and build, the table
//! alignment, the stage-level flags the items must share and the `u32` kernel argument.

use super::super::super::core::error::{Error, Result};
use super::super::super::core::meta::Meta;
use super::super::super::kernels::cuda::rt::Arg;
use super::super::super::sample::args::Args;
use super::super::stage::StageSpec;
use super::Call;

/// Item `k`'s stage, built from its options through the stage's own `Spec` (an absent
/// `include`/`exclude` is `None`: the device item is the selected image).
pub(super) fn built<S: StageSpec>(call: &Call, k: usize) -> Result<S> {
    build_opts(call.items[k].clone())
}

/// `S` from one item's options, the selection options defaulted where the stage declares them.
pub(super) fn build_opts<S: StageSpec>(mut o: Vec<(String, Meta)>) -> Result<S> {
    let declared = S::SPEC.names();
    for sel in ["include", "exclude"] {
        if declared.contains(&sel) && !o.iter().any(|(n, _)| n == sel) {
            o.push((sel.into(), Meta::None));
        }
    }
    let a = Args::new(&S::SPEC, &o)?;
    Ok(S::build(&a)?)
}

pub(super) fn aligned(b: usize) -> usize {
    b.div_ceil(256) * 256
}

/// One flag per item that every item agrees on (a stage-level option).
pub(super) fn same<T: PartialEq + Copy + std::fmt::Debug>(v: &[T], what: &str) -> Result<T> {
    match v.split_first() {
        Some((f, rest)) if rest.iter().all(|x| x == f) => Ok(*f),
        _ => Err(Error::Value(format!(
            "the items of one device call must share {what}, got {v:?}"
        ))),
    }
}

pub(super) fn u(v: usize) -> Arg {
    Arg::U(v as u32)
}
