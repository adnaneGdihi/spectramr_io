//! A blank `dataset` or `layout` block from a schema table, and dotted overrides on it. A key a
//! profile does not set is `null`, `[]`, `false` or `{}`, so it is present and says "unknown".

use super::super::core::error::Result;
use super::super::core::py_json::{Value, float_repr};
use super::schema::{Field, Kind};
use super::strict::bad;

/// A literal in a profile table.
pub enum V {
    S(&'static str),
    U(u64),
    B(bool),
    L(&'static [&'static str]),
    NL(&'static [f64]),
    R(&'static [(&'static str, &'static str)]),
}

fn num(x: f64) -> Value {
    let mut t = String::new();
    // A literal in a profile table is finite.
    let _ = float_repr(x, &mut t);
    Value::Num(x, t)
}

impl V {
    fn value(&self) -> Value {
        let s = |x: &str| Value::Str(x.to_owned());
        match self {
            V::S(x) => s(x),
            V::U(n) => Value::Num(*n as f64, n.to_string()),
            V::B(b) => Value::Bool(*b),
            V::L(l) => Value::Arr(l.iter().map(|x| s(x)).collect()),
            V::NL(l) => Value::Arr(l.iter().map(|&x| num(x)).collect()),
            V::R(r) => Value::Obj(r.iter().map(|(k, v)| ((*k).to_owned(), s(v))).collect()),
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
                    Kind::Roles => Value::Obj(vec![]),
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
    *at = v.value();
    Ok(())
}

pub fn filled(spec: &[Field], table: &[(&str, V)]) -> Result<Value> {
    let mut v = blank(spec);
    table.iter().try_for_each(|(k, x)| set(&mut v, k, x))?;
    Ok(v)
}
