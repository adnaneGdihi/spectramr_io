//! The tensor rebuilds a `.pt` pickle may call (`_rebuild_tensor_v2`, `_rebuild_tensor_v3`,
//! `_rebuild_parameter`): arguments checked by type and arity, then every reachable element
//! checked against the storage. A tensor exists only after `tensor` accepts it.

use super::error::{Error, Result};
use super::pt_value::{Callable, Elem, StorageRef, Tensor, Val, refuse};
use std::rc::Rc;

pub const MAX_RANK: usize = 64;

pub(super) fn index(v: &Val, what: &str) -> Result<usize> {
    match v {
        Val::Int(i) => {
            usize::try_from(*i).map_err(|_| Error::Value(format!("{what} is negative ({i})")))
        }
        other => Err(Error::Value(format!(
            "{what} must be an int, got {}",
            other.kind()
        ))),
    }
}

pub(super) fn dims(v: &Val, what: &str) -> Result<Vec<usize>> {
    let Val::Tuple(t) = v else {
        return Err(Error::Value(format!(
            "{what} must be a tuple, got {}",
            v.kind()
        )));
    };
    if t.len() > MAX_RANK {
        return Err(Error::Value(format!(
            "{what} has rank {} (limit {MAX_RANK})",
            t.len()
        )));
    }
    t.iter().map(|x| index(x, what)).collect()
}

fn hooks(v: &Val) -> Result<()> {
    match v {
        Val::None | Val::Dict(_) => Ok(()),
        other => Err(refuse(&format!(
            "tensor backward_hooks of type {}",
            other.kind()
        ))),
    }
}

/// `_rebuild_tensor_v2(storage, offset, size, stride, requires_grad, backward_hooks)`: a typed
/// storage. A seventh (metadata) argument is refused as an unknown layout.
pub(super) fn rebuild_tensor(a: &[Val]) -> Result<Val> {
    let [Val::Storage(st), off, size, stride, Val::Bool(rg), hk] = a else {
        return Err(Error::Value(format!(
            "_rebuild_tensor_v2 takes 6 arguments (storage, offset, size, stride, requires_grad, \
             backward_hooks), got {}",
            a.len()
        )));
    };
    hooks(hk)?;
    let elem = st
        .typed
        .ok_or_else(|| Error::Value("_rebuild_tensor_v2 over an UntypedStorage".into()))?;
    let t = tensor(
        st,
        elem,
        index(off, "storage offset")?,
        dims(size, "size")?,
        dims(stride, "stride")?,
        *rg,
    )?;
    Ok(Val::Tensor(Rc::new(t)))
}

/// `_rebuild_tensor_v3(storage, offset, size, stride, requires_grad, backward_hooks, dtype)`: an
/// UntypedStorage read as `dtype`. Offset and strides count elements of `dtype`.
pub(super) fn rebuild_tensor_v3(a: &[Val]) -> Result<Val> {
    let [
        Val::Storage(st),
        off,
        size,
        stride,
        Val::Bool(rg),
        hk,
        Val::Callable(Callable::Dtype(elem)),
    ] = a
    else {
        return Err(Error::Value(format!(
            "_rebuild_tensor_v3 takes 7 arguments (storage, offset, size, stride, requires_grad, \
             backward_hooks, dtype), got {}",
            a.len()
        )));
    };
    hooks(hk)?;
    if st.typed.is_some() {
        return Err(Error::Value(
            "_rebuild_tensor_v3 over a typed storage".into(),
        ));
    }
    let t = tensor(
        st,
        *elem,
        index(off, "storage offset")?,
        dims(size, "size")?,
        dims(stride, "stride")?,
        *rg,
    )?;
    Ok(Val::Tensor(Rc::new(t)))
}

/// `_rebuild_parameter(data, requires_grad, backward_hooks)`: the data tensor, unchanged.
pub(super) fn rebuild_param(a: &[Val]) -> Result<Val> {
    match a {
        [Val::Tensor(t), Val::Bool(_), hk] => {
            hooks(hk)?;
            Ok(Val::Tensor(t.clone()))
        }
        _ => Err(Error::Value(format!(
            "_rebuild_parameter takes (tensor, requires_grad, backward_hooks), got {} arguments",
            a.len()
        ))),
    }
}

/// A tensor over `st`, refused unless every element it can reach lies inside the storage. Sizes
/// and strides are multiplied with checked arithmetic, so no value wraps.
pub fn tensor(
    st: &Rc<StorageRef>,
    elem: Elem,
    offset: usize,
    shape: Vec<usize>,
    strides: Vec<usize>,
    requires_grad: bool,
) -> Result<Tensor> {
    let n = st.nbytes / elem.dtype.size() as u64;
    let overflow = || Error::Value("tensor size overflows".into());
    if shape.len() != strides.len() {
        return Err(Error::Value(format!(
            "tensor has {} sizes but {} strides",
            shape.len(),
            strides.len()
        )));
    }
    let numel = shape
        .iter()
        .try_fold(1usize, |acc, &d| acc.checked_mul(d))
        .ok_or_else(overflow)?;
    if numel == 0 {
        if offset as u64 > n {
            return Err(Error::Value(format!(
                "storage offset {offset} is past {n} elements"
            )));
        }
    } else {
        let mut last = offset;
        for (&d, &s) in shape.iter().zip(&strides) {
            let step = (d - 1).checked_mul(s).ok_or_else(overflow)?;
            last = last.checked_add(step).ok_or_else(overflow)?;
        }
        if last as u64 >= n {
            return Err(Error::Value(format!(
                "tensor reaches element {last} of storage {} with {n} elements",
                st.key
            )));
        }
    }
    Ok(Tensor {
        elem,
        storage: st.clone(),
        offset,
        shape,
        strides,
        requires_grad,
    })
}
