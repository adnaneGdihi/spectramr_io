//! `check`: a parsed value against a `schema` table. Missing and unknown keys, a wrong type and a
//! name outside a closed vocabulary each raise with the path of the value.

use super::super::core::error::Result;
use super::super::core::py_json::Value;
use super::schema::{Field, Kind};
use super::strict::{Fields, array, bad, opt_string, opt_uint, string, uint};

pub fn check_obj(v: &Value, spec: &[Field], path: &str) -> Result<()> {
    let mut obj = Fields::new(v, path)?;
    for fld in spec {
        let p = obj.path(fld.key);
        match &fld.kind {
            Kind::Maybe(inner) => obj.opt(fld.key)?.map_or(Ok(()), |v| check(v, inner, &p))?,
            kind => check(obj.req(fld.key)?, kind, &p)?,
        }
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
        Kind::UInt => uint(v, path).map(drop),
        Kind::OptNum if matches!(v, Value::Null) => Ok(()),
        Kind::OptNum => finite(v, path),
        Kind::Bool if matches!(v, Value::Bool(_)) => Ok(()),
        Kind::Bool => bad(path, "expected true or false"),
        Kind::StrList => each(v, path, |x, p| string(x, p).map(drop)),
        Kind::NumList => each(v, path, finite),
        Kind::Choice(voc) => voc.check(string(v, path)?, path),
        Kind::OptChoice(voc) => opt_string(v, path)?.map_or(Ok(()), |s| voc.check(s, path)),
        Kind::ChoiceList(voc) => each(v, path, |x, p| voc.check(string(x, p)?, p)),
        Kind::Obj(spec) => check_obj(v, spec, path),
        Kind::Maybe(inner) => check(v, inner, path),
    }
}
