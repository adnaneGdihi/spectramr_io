//! Strict access to parsed JSON: an object taken apart key by key with every unknown or
//! duplicate key refused, and typed extractors that name the path of the value they refuse.

use super::super::core::error::{Error, Result};
use super::super::core::py_json::Value;

pub fn bad<T>(path: &str, what: impl std::fmt::Display) -> Result<T> {
    Err(Error::Value(format!("{path}: {what}")))
}

/// The members of object `v` by position in `keys` (`None` for an absent key). An unknown or a
/// duplicate key raises; `at` names the object and runs only on an error. Consumes `v`, so the
/// values move out instead of being copied.
pub fn split_object(
    v: Value,
    keys: &[&str],
    at: &dyn Fn() -> String,
) -> Result<Vec<Option<Value>>> {
    let Value::Obj(items) = v else {
        return bad(&at(), "expected an object");
    };
    let mut out: Vec<Option<Value>> = (0..keys.len()).map(|_| None).collect();
    for (k, x) in items {
        match keys.iter().position(|n| *n == k) {
            None => {
                return bad(
                    &at(),
                    format!("unknown key {k:?}; legal keys: {}", keys.join(", ")),
                );
            }
            Some(i) if out[i].is_some() => return bad(&at(), format!("duplicate key {k:?}")),
            Some(i) => out[i] = Some(x),
        }
    }
    Ok(out)
}

/// An object read key by key without consuming it; `finish` raises on any key nobody asked for.
pub struct Fields<'a> {
    path: String,
    items: &'a [(String, Value)],
    used: Vec<bool>,
    asked: Vec<&'static str>,
}

impl<'a> Fields<'a> {
    pub fn new(v: &'a Value, path: &str) -> Result<Self> {
        let Value::Obj(items) = v else {
            return bad(path, "expected an object");
        };
        Ok(Self {
            path: path.to_owned(),
            items,
            used: vec![false; items.len()],
            asked: Vec::new(),
        })
    }

    pub fn path(&self, key: &str) -> String {
        format!("{}.{key}", self.path)
    }

    pub fn opt(&mut self, key: &'static str) -> Result<Option<&'a Value>> {
        self.asked.push(key);
        let Some(i) = self.items.iter().position(|(k, _)| k == key) else {
            return Ok(None);
        };
        if self.items[i + 1..].iter().any(|(k, _)| k == key) {
            return bad(&self.path, format!("duplicate key {key:?}"));
        }
        self.used[i] = true;
        Ok(Some(&self.items[i].1))
    }

    pub fn req(&mut self, key: &'static str) -> Result<&'a Value> {
        match self.opt(key)? {
            Some(v) => Ok(v),
            None => bad(&self.path(key), "required key is missing"),
        }
    }

    pub fn finish(self) -> Result<()> {
        match self.used.iter().position(|u| !u) {
            None => Ok(()),
            Some(i) => bad(
                &self.path,
                format!(
                    "unknown key {:?}; legal keys: {}",
                    self.items[i].0,
                    self.asked.join(", ")
                ),
            ),
        }
    }
}

pub fn string<'a>(v: &'a Value, path: &str) -> Result<&'a str> {
    match v {
        Value::Str(s) => Ok(s),
        _ => bad(path, "expected a string"),
    }
}

pub fn opt_string<'a>(v: &'a Value, path: &str) -> Result<Option<&'a str>> {
    match v {
        Value::Null => Ok(None),
        _ => string(v, path).map(Some),
    }
}

pub fn uint(v: &Value, path: &str) -> Result<u64> {
    match v {
        Value::Num(_, text) => text
            .parse()
            .or_else(|_| bad(path, format!("expected a non-negative integer, got {text}"))),
        _ => bad(path, "expected a non-negative integer"),
    }
}

pub fn opt_uint(v: &Value, path: &str) -> Result<Option<u64>> {
    match v {
        Value::Null => Ok(None),
        _ => uint(v, path).map(Some),
    }
}

pub fn array<'a>(v: &'a Value, path: &str) -> Result<&'a [Value]> {
    match v {
        Value::Arr(a) => Ok(a),
        _ => bad(path, "expected an array"),
    }
}

/// `v` as an array of strings.
pub fn strings(v: &Value, path: &str) -> Result<Vec<String>> {
    array(v, path)?
        .iter()
        .map(|x| Ok(string(x, path)?.to_owned()))
        .collect()
}
