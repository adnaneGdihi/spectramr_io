//! `check`: a parsed value against a `schema` table. Missing and unknown keys, a wrong type and a
//! name outside a closed vocabulary each raise with the path of the value.

use super::super::core::error::Result;
use super::super::core::py_json::Value;
use super::schema::{Field, Kind};
use super::strict::{Fields, array, bad, opt_string, opt_uint, string};

pub fn check_obj(v: &Value, spec: &[Field], path: &str) -> Result<()> {
    let mut obj = Fields::new(v, path)?;
    for fld in spec {
        let p = obj.path(fld.key);
        check(obj.req(fld.key)?, &fld.kind, &p)?;
    }
    obj.finish()
}

fn each<'a>(v: &'a Value, path: &str, f: impl Fn(&'a Value, &str) -> Result<()>) -> Result<()> {
    array(v, path)?
        .iter()
        .enumerate()
        .try_for_each(|(i, x)| f(x, &format!("{path}[{i}]")))
}

fn finite(v: &Value, path: &str) -> Result<()> {
    match v {
        Value::Num(x, _) if x.is_finite() => Ok(()),
        _ => bad(path, "expected a finite number"),
    }
}

pub fn check(v: &Value, kind: &Kind, path: &str) -> Result<()> {
    match kind {
        Kind::Str => match string(v, path)? {
            "" => bad(path, "must not be empty"),
            _ => Ok(()),
        },
        Kind::OptStr => opt_string(v, path).map(drop),
        Kind::OptUInt => opt_uint(v, path).map(drop),
        Kind::OptNum if matches!(v, Value::Null) => Ok(()),
        Kind::OptNum => finite(v, path),
        Kind::Bool if matches!(v, Value::Bool(_)) => Ok(()),
        Kind::Bool => bad(path, "expected true or false"),
        Kind::StrList => each(v, path, |x, p| string(x, p).map(drop)),
        Kind::NumList => each(v, path, finite),
        Kind::Choice(voc) => voc.check(string(v, path)?, path),
        Kind::OptChoice(voc) => opt_string(v, path)?.map_or(Ok(()), |s| voc.check(s, path)),
        Kind::ChoiceList(voc) => each(v, path, |x, p| voc.check(string(x, p)?, p)),
        Kind::Roles => match v {
            Value::Obj(items) => items.iter().try_for_each(|(k, role)| {
                super::vocab::ROLE.check(string(role, &format!("{path}.{k}"))?, path)
            }),
            _ => bad(path, "expected an object of contrast roles"),
        },
        Kind::Obj(spec) => check_obj(v, spec, path),
    }
}
