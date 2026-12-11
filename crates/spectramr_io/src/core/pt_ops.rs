//! The pickle operations on values: the allowlist of globals a `.pt` may name, and REDUCE, BUILD
//! and BINPERSID. Each refuses whatever it does not recognise.

use super::error::{Error, Result};
use super::pt_elem::{dtype_elem, storage_elem};
use super::pt_rebuild::{rebuild_param, rebuild_tensor, rebuild_tensor_v3};
use super::pt_value::{Callable, Dict, StorageRef, Val, refuse};
use std::cell::RefCell;
use std::rc::Rc;

/// The allowlisted callable for `module.name`, or `None` (the caller refuses it by name).
pub fn global(module: &str, name: &str) -> Option<Callable> {
    match (module, name) {
        ("torch._utils", "_rebuild_tensor_v2") => Some(Callable::RebuildV2),
        ("torch._utils", "_rebuild_tensor_v3") => Some(Callable::RebuildV3),
        ("torch._utils", "_rebuild_parameter") => Some(Callable::RebuildParam),
        ("collections", "OrderedDict") => Some(Callable::OrderedDict),
        ("torch.storage", "UntypedStorage") => Some(Callable::Untyped),
        ("torch", n) => storage_elem(n)
            .map(Callable::Storage)
            .or_else(|| dtype_elem(n).map(Callable::Dtype)),
        _ => None,
    }
}

/// `REDUCE`: rebuilds a tensor, a parameter or an OrderedDict. Any other callable is refused.
pub fn reduce(callable: &Val, args: &Val) -> Result<Val> {
    let Val::Callable(c) = callable else {
        return Err(refuse(&format!("REDUCE of a {} value", callable.kind())));
    };
    let Val::Tuple(a) = args else {
        return Err(refuse(&format!(
            "REDUCE of {} with non-tuple arguments",
            c.name()
        )));
    };
    match c {
        Callable::RebuildV2 => rebuild_tensor(a),
        Callable::RebuildV3 => rebuild_tensor_v3(a),
        Callable::RebuildParam => rebuild_param(a),
        Callable::OrderedDict if a.is_empty() => {
            let mut d = Dict::default();
            d.ordered = true;
            Ok(Val::Dict(Rc::new(RefCell::new(d))))
        }
        Callable::OrderedDict => Err(refuse("OrderedDict with arguments")),
        Callable::Storage(_) | Callable::Untyped | Callable::Dtype(_) => {
            Err(refuse(&format!("REDUCE of {}", c.name())))
        }
    }
}

/// `BUILD`: torch sets an OrderedDict's `_metadata` this way. Only that target and a dict state
/// are accepted; the state (inert version data) is dropped, not applied.
pub fn build_check(target: &Val, state: &Val) -> Result<()> {
    match (target, state) {
        (Val::Dict(d), Val::Dict(_)) if d.borrow().ordered => Ok(()),
        _ => Err(refuse(
            "BUILD on anything but an OrderedDict with a dict state",
        )),
    }
}

/// `BINPERSID`: `('storage', torch.<X>Storage, key, location, numel)` is the only persistent id.
pub fn persistent(pid: &Val) -> Result<Val> {
    let Val::Tuple(t) = pid else {
        return Err(refuse("persistent id that is not a tuple"));
    };
    match t.as_slice() {
        [
            Val::Str(tag),
            Val::Callable(class),
            Val::Str(key),
            Val::Str(loc),
            Val::Int(n),
        ] if &**tag == "storage" && matches!(class, Callable::Storage(_) | Callable::Untyped) => {
            let n = u64::try_from(*n)
                .map_err(|_| Error::Value(format!("storage {key} has a negative numel")))?;
            let (typed, nbytes) = match class {
                Callable::Storage(e) => (Some(*e), n.checked_mul(e.dtype.size() as u64)),
                _ => (None, Some(n)),
            };
            let nbytes =
                nbytes.ok_or_else(|| Error::Value(format!("storage {key} size overflows")))?;
            Ok(Val::Storage(Rc::new(StorageRef {
                typed,
                key: key.clone(),
                nbytes,
                location: loc.clone(),
            })))
        }
        [Val::Str(tag), ..] if &**tag != "storage" => Err(refuse(&format!(
            "persistent id {tag:?} (only \"storage\" is accepted)"
        ))),
        _ => Err(refuse("persistent id of an unexpected shape")),
    }
}
