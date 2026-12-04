//! The volume selections NIfTI, MetaImage and NRRD share: the whole array, or index `k` of its
//! last axis (`(Ellipsis, k)`), which is one contiguous run of elements in file (Fortran) order.

use super::error::{Error, Result};
use super::select::{Ax, Form, Selector};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Select {
    All,
    /// `(Ellipsis, k)`: one index on the last on-disk axis (negative counts from the end).
    Last(i64),
}

/// `None` or `()` is the whole array; `(Ellipsis, k)` is index `k` of the last axis.
pub fn from_selector(sel: &Selector) -> Result<Select> {
    match (sel.form, sel.items.as_slice()) {
        (Form::None, _) | (Form::Tuple, []) => Ok(Select::All),
        (Form::Tuple, [Ax::Ellipsis, Ax::Int(k)]) => Ok(Select::Last(*k)),
        _ => Err(Error::Value(format!(
            "selector must be None, () or (Ellipsis, int); got {}",
            sel.repr
        ))),
    }
}

/// The product of `dims`, refusing overflow.
pub fn element_count(dims: &[usize]) -> Result<usize> {
    dims.iter()
        .try_fold(1usize, |a, &d| a.checked_mul(d))
        .ok_or_else(|| Error::Value(format!("shape {dims:?} overflows")))
}

/// Element range `(start, count)` and output shape for `sel`; `Err(Index)` when out of range.
pub fn select(dims: &[usize], sel: Select) -> Result<(usize, usize, Vec<usize>)> {
    let total = element_count(dims)?;
    let Select::Last(k) = sel else {
        return Ok((0, total, dims.to_vec()));
    };
    let Some((&last, rest)) = dims.split_last() else {
        return Err(Error::Value(
            "an array with no axes has no last axis".into(),
        ));
    };
    let idx = if k < 0 { k + last as i64 } else { k };
    if last == 0 || idx < 0 || idx >= last as i64 {
        return Err(Error::Index(format!(
            "slice index {k} out of range for last axis of size {last} (shape {dims:?})"
        )));
    }
    let n = total / last;
    Ok((idx as usize * n, n, rest.to_vec()))
}
