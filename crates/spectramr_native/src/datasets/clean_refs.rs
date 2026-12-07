//! `MetaEvalCleanRefsDataset` (`meta_eval_clean_refs.py`, family `meta_eval_clean_refs`): each
//! entry is one `.pt` file, opened by the crate's archive reader (`core::pt_archive`, the
//! `weights_only` unpickler). A dict root yields its `image`, else `clean`, else first value other
//! than `coil_axis`, and its `coil_axis`; a tensor root is itself. A value that is no tensor serves
//! an empty item (the shell's `None`). The tensor is read by `steps::read_pt` and coerced as
//! `_as_channel_slice` does (complex refused; `coil_axis` moved first; `(H, W)` gains a leading
//! axis; `(1, H, W)` kept; any other shape refused with the owner's text), then `.float()`: one
//! `held_permuted` pass to float32 whatever the precision plan, as the owner casts.
//!
//! Item: the plain field `image`. Equivalence: bitwise (a read, a cast, a permutation).

use super::super::core::dtype::DType;
use super::super::core::error::{Error, Result};
use super::super::core::pt_archive;
use super::super::core::pt_value::{Key as PtKey, Val};
use super::super::sample::{Entry as Slot, Subject, pyrepr};
use super::family::{Family, Key};
use super::held::held_permuted;
use super::index::Entry;
use super::item::Item;
use super::options::Options;
use super::steps::read_pt;
use std::path::Path;

pub struct CleanRefs;

/// Python's repr of a `coil_axis` value, for the owner's refusal text.
fn repr(v: &Val) -> String {
    match v {
        Val::Int(i) => i.to_string(),
        Val::Bool(b) => if *b { "True" } else { "False" }.into(),
        Val::Float(x) => pyrepr::float(*x),
        Val::Str(s) => pyrepr::string(s),
        other => format!("<{}>", other.kind()),
    }
}

/// The entry path (`pt_list`) of the tensor the owner picks, its `coil_axis`, or `None` when the
/// picked value is not a tensor.
fn pick(root: &Val, path: &str) -> Result<Option<(String, Option<Val>)>> {
    let Val::Dict(d) = root else {
        return Ok(matches!(root, Val::Tensor(_)).then(|| (String::new(), None)));
    };
    let d = d.borrow();
    let named = |k: &str| PtKey::Str(k.into());
    let coil = d
        .get(&named("coil_axis"))
        .filter(|v| !matches!(v, Val::None));
    let chosen = ["image", "clean"]
        .iter()
        .find_map(|k| d.get(&named(k)).map(|v| (named(k), v)))
        .or_else(|| {
            d.entries
                .iter()
                .find(|(k, _)| *k != named("coil_axis"))
                .map(|(k, v)| (k.clone(), v))
        });
    let Some((key, value)) = chosen else {
        return Err(Error::Runtime(format!(
            "{path}: the dict holds no value besides coil_axis (the owner's next() raises \
             StopIteration)"
        )));
    };
    if !matches!(value, Val::Tensor(_)) {
        return Ok(None);
    }
    let key = match key {
        PtKey::Str(s) => s.to_string(),
        PtKey::Int(i) => i.to_string(),
    };
    Ok(Some((key, coil.cloned())))
}

/// `_as_channel_slice`'s permutation of a tensor of `shape`, or its refusal.
fn channel_perm(shape: &[usize], coil: Option<&Val>, path: &str) -> Result<Vec<usize>> {
    let sh = pyrepr::shape(shape);
    if let Some(c) = coil {
        let axis = match c {
            Val::Int(k) if shape.len() == 3 && (-3..3).contains(k) => Some(k.rem_euclid(3)),
            _ => None,
        };
        let Some(a) = axis else {
            return Err(Error::Value(format!(
                "{path}: coil_axis={} must be an int axis of a 3-D [C, H, W] tensor; got shape \
                 {sh}.",
                repr(c)
            )));
        };
        let a = a as usize;
        return Ok(std::iter::once(a)
            .chain((0..3).filter(|&i| i != a))
            .collect());
    }
    match shape {
        [_, _] => Ok(vec![0, 1]),
        [1, _, _] => Ok(vec![0, 1, 2]),
        _ => Err(Error::Value(format!(
            "{path}: shape {sh} is not a slice. meta-evaluate is slice-wise: save [H, W] or \
             [1, H, W], or a dict {{'image': t, 'coil_axis': k}} for coils. A stack of slices \
             or a volume belongs in sim2rank --mode 3d."
        ))),
    }
}

impl Family for CleanRefs {
    fn parse(_o: &Options<'_>) -> Result<Self> {
        Ok(CleanRefs)
    }

    fn item(&self, _i: usize, e: &Entry, _key: &Key) -> Result<Item> {
        let archive = pt_archive::open(Path::new(&e.path))?;
        let mut slots = Vec::new();
        let mut order = Vec::new();
        if let Some((key, coil)) = pick(&archive.root, &e.path)? {
            drop(archive);
            let t = read_pt(&e.path, Some(key))?;
            if t.dtype().is_complex() {
                return Err(Error::Value(format!(
                    "{}: complex reference {}; casting to float would drop the imaginary part. \
                     Save the magnitude (or the real image) instead.",
                    e.path,
                    pyrepr::shape(t.shape())
                )));
            }
            let perm = channel_perm(t.shape(), coil.as_ref(), &e.path)?;
            let mut data = held_permuted(t, None, DType::F32, &perm)?;
            if perm.len() == 2 {
                let sh = data.shape().to_vec();
                data = data.reshaped(&[1, sh[0], sh[1]])?;
            }
            slots.push(("image".to_owned(), Slot::Array { data, bool: false }));
            order.push("image".to_owned());
        }
        Ok(Item {
            subject: Subject::fields(slots),
            links: Vec::new(),
            order,
            plain: Vec::new(),
            notes: Vec::new(),
        })
    }
}

#[cfg(test)]
#[path = "tests_clean_refs.rs"]
mod tests;
