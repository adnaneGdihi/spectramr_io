//! Strict access to parsed JSON: an object whose every key must be asked for, and typed
//! extractors that name the path of the value they refuse.

use super::super::core::error::{Error, Result};
use super::super::core::py_json::Value;

pub fn bad<T>(path: &str, what: impl std::fmt::Display) -> Result<T> {
    Err(Error::Value(format!("{path}: {what}")))
}

/// An object read key by key; `finish` raises on any key nobody asked for.
pub struct Fields<'a> {
    path: String,
    items: &'a [(String, Value)],
    asked: Vec<&'static str>,
}

impl<'a> Fields<'a> {
    pub fn new(v: &'a Value, path: &str) -> Result<Self> {
        let Value::Obj(items) = v else {
            return bad(path, "expected an object");
        };
        for (i, (k, _)) in items.iter().enumerate() {
            if items[..i].iter().any(|(o, _)| o == k) {
                return bad(path, format!("duplicate key {k:?}"));
            }
        }
        Ok(Self {
            path: path.to_owned(),
            items,
            asked: Vec::new(),
        })
    }

    pub fn path(&self, key: &str) -> String {
        format!("{}.{key}", self.path)
    }

    pub fn opt(&mut self, key: &'static str) -> Option<&'a Value> {
        self.asked.push(key);
        self.items.iter().find(|(k, _)| k == key).map(|(_, v)| v)
    }

    pub fn req(&mut self, key: &'static str) -> Result<&'a Value> {
        let path = self.path(key);
        self.opt(key)
            .map_or_else(|| bad(&path, "required key is missing"), Ok)
    }

    pub fn finish(self) -> Result<()> {
        match self
            .items
            .iter()
            .find(|(k, _)| !self.asked.contains(&k.as_str()))
        {
            None => Ok(()),
            Some((k, _)) => bad(
                &self.path,
                format!("unknown key {k:?}; legal keys: {}", self.asked.join(", ")),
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

pub fn opt_float(v: &Value, path: &str) -> Result<Option<f64>> {
    match v {
        Value::Null => Ok(None),
        Value::Num(x, _) if x.is_finite() => Ok(Some(*x)),
        _ => bad(path, "expected a finite number or null"),
    }
}

pub fn array<'a>(v: &'a Value, path: &str) -> Result<&'a [Value]> {
    match v {
        Value::Arr(a) => Ok(a),
        _ => bad(path, "expected an array"),
    }
}
