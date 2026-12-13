//! The per-item host entries the head mount reads and removes: the `[coils, groups]` layout and
//! the divisors (`Meta::Floats`, one value per key).

use super::super::super::core::error::{Error, Result};
use super::super::super::sample::subject::Meta;
use super::{Call, batch, meta};

/// The layout every item carries; items that disagree cannot share one device call.
pub fn layout(call: &Call, key: &str) -> Result<(usize, usize)> {
    let mut out = None;
    for k in 0..batch(call)? {
        let m = meta(call, k, key);
        let bad = || {
            Error::Value(format!(
                "CoilCombineTransform: layout {key:?} holds no [coil, group] sizes: {m:?}"
            ))
        };
        let size = |v: &Meta| match v {
            Meta::Int(i) if *i > 0 => usize::try_from(*i).ok(),
            _ => None,
        };
        let v = match m {
            Some(Meta::List(l) | Meta::Tuple(l)) => match l.as_slice() {
                [c, g] => (size(c).ok_or_else(bad)?, size(g).ok_or_else(bad)?),
                _ => return Err(bad()),
            },
            _ => return Err(bad()),
        };
        if out.is_some_and(|o| o != v) {
            return Err(Error::Unsupported(format!(
                "CoilCombineTransform: the items of one device call carry different {key:?} layouts"
            )));
        }
        out = Some(v);
    }
    out.ok_or_else(|| Error::Value("CoilCombineTransform: no items".into()))
}

/// `[divisor][item][key]`.
pub fn divisors(call: &Call, names: &[String], n: usize) -> Result<Vec<Vec<Vec<f64>>>> {
    let b = batch(call)?;
    names
        .iter()
        .map(|name| {
            (0..b)
                .map(|k| match meta(call, k, name) {
                    Some(Meta::Floats { values, .. }) if values.len() == n => Ok(values.clone()),
                    _ => Err(Error::Value(format!(
                        "CoilCombineTransform divisor {name:?} must be {n} floats, one per key"
                    ))),
                })
                .collect()
        })
        .collect()
}
