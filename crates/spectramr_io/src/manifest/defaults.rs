//! A blank `dataset` or `layout` block from a schema table, and dotted overrides on it. A key a
//! profile does not set is `null`, `[]`, `false` or `{}`, so it is present and says "unknown".

use super::super::core::error::Result;
use super::super::core::py_json::Value;
use super::schema::{Field, Kind};
use super::strict::bad;

/// A literal for `set`; the scanner sets counts, the tests set blocks.
#[cfg_attr(not(test), allow(dead_code))]
pub enum V {
    S(&'static str),
    U(u64),
    L(&'static [&'static str]),
}

impl V {
    fn value(&self) -> Value {
        let s = |x: &str| Value::Str(x.to_owned());
        match self {
            V::S(x) => s(x),
            V::U(n) => Value::Num(*n as f64, n.to_string()),
            V::L(l) => Value::Arr(l.iter().map(|x| s(x)).collect()),
        }
    }
}

pub fn blank(spec: &[Field]) -> Value {
    Value::Obj(
        spec.iter()
            .map(|f| {
                let v = match &f.kind {
                    Kind::Obj(inner) => blank(inner),
                    Kind::StrList | Kind::NumList | Kind::ChoiceList(_) => Value::Arr(vec![]),
                    Kind::Bool => Value::Bool(false),
                    _ => Value::Null,
                };
                (f.key.to_owned(), v)
            })
            .collect(),
    )
}

/// Sets `a.b.c` in `root`; a path the schema does not have raises.
pub fn set(root: &mut Value, dotted: &str, v: &V) -> Result<()> {
    set_value(root, dotted, v.value())
}

pub fn set_value(root: &mut Value, dotted: &str, v: Value) -> Result<()> {
    let mut at = root;
    for part in dotted.split('.') {
        let Value::Obj(items) = at else {
            return bad(dotted, "is not inside an object");
        };
        let Some((_, next)) = items.iter_mut().find(|(k, _)| k == part) else {
            return bad(dotted, format!("{part:?} is not a schema key"));
        };
        at = next;
    }
    *at = v;
    Ok(())
}

/// Overlays `ov` on `base` by `spec`: an object block merges key by key, anything else is
/// replaced; a key the schema does not have raises.
pub fn merge(spec: &[Field], base: &mut Value, ov: &Value, path: &str) -> Result<()> {
    let Value::Obj(items) = ov else {
        return bad(path, "expected an object");
    };
    let Value::Obj(cur) = base else {
        return bad(path, "is not an object block");
    };
    for (k, v) in items {
        let at = format!("{path}.{k}");
        let Some(fld) = spec.iter().find(|f| f.key == k) else {
            return bad(&at, "is not a schema key");
        };
        let slot = &mut cur
            .iter_mut()
            .find(|(n, _)| n == k)
            .expect("blank has every key")
            .1;
        match &fld.kind {
            Kind::Obj(inner) => merge(inner, slot, v, &at)?,
            _ => *slot = v.clone(),
        }
    }
    Ok(())
}
