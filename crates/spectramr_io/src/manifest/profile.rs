//! The dataset profiles: what no file says (origin, license, acquisition, roles) and how the
//! scanner reads the tree, as data under `profiles/*.json` (one file per family). A key in
//! `profiles/refusals.json` is refused or skipped by name with its reason; any other key is
//! unknown. The `dataset` and `layout` overrides are checked against the schema when read.

use super::super::core::error::{Error, Result};
use super::super::core::py_json::{self, Value};
use super::check::check_obj;
use super::defaults::{blank, merge, set_value};
use super::scan_kind::{Scan, scan};
use super::schema::{DATASET, LAYOUT};
use super::strict::{Fields, array, bad, string};
use std::sync::OnceLock;

#[derive(Debug)]
pub struct Profile {
    pub key: String,
    /// The tree under the databases directory; absent for a layout-only profile.
    pub path: Option<String>,
    pub scan: Scan,
    dataset: Value,
    layout: Value,
}

#[derive(Debug)]
pub struct Refusal {
    pub key: String,
    /// `refused` or `skipped`.
    pub outcome: String,
    pub reason: String,
}

pub struct Table {
    pub profiles: Vec<Profile>,
    pub refusals: Vec<Refusal>,
}

impl Profile {
    pub fn dataset(&self) -> Result<Value> {
        let mut v = blank(DATASET);
        merge(DATASET, &mut v, &self.dataset, "dataset")?;
        set_value(&mut v, "kind", Value::Str(self.key.clone()))?;
        check_obj(&v, DATASET, "dataset")
            .map_err(|e| Error::Value(format!("profile {}: {e}", self.key)))?;
        Ok(v)
    }

    pub fn layout(&self) -> Result<Value> {
        let mut v = blank(LAYOUT);
        merge(LAYOUT, &mut v, &self.layout, "layout")?;
        check_obj(&v, LAYOUT, "layout")
            .map_err(|e| Error::Value(format!("profile {}: {e}", self.key)))?;
        Ok(v)
    }
}

pub(super) fn from_value(v: &Value) -> Result<Profile> {
    let mut f = Fields::new(v, "profile")?;
    let key = string(f.req("key")?, "key")?.to_owned();
    let path = match f.req("path")? {
        Value::Null => None,
        p => Some(string(p, "path")?.to_owned()),
    };
    let (scan_v, dataset, layout) = (f.req("scan")?, f.req("dataset")?.clone(), f.req("layout")?);
    let scan = scan(scan_v, &key, layout)?;
    let layout = layout.clone();
    f.finish()?;
    Ok(Profile {
        key,
        path,
        scan,
        dataset,
        layout,
    })
}

fn refusal(v: &Value) -> Result<Refusal> {
    let mut f = Fields::new(v, "refusal")?;
    let mut s = |k: &'static str| -> Result<String> { Ok(string(f.req(k)?, k)?.to_owned()) };
    let r = Refusal {
        key: s("key")?,
        outcome: s("outcome")?,
        reason: s("reason")?,
    };
    f.finish()?;
    match r.outcome.as_str() {
        "refused" | "skipped" => Ok(r),
        o => bad(
            &r.key,
            format!("outcome {o:?} is neither refused nor skipped"),
        ),
    }
}

const FILES: [(&str, &str); 9] = [
    ("fastmri", include_str!("profiles/fastmri.json")),
    ("m4raw", include_str!("profiles/m4raw.json")),
    ("ulf", include_str!("profiles/ulf.json")),
    ("cfl", include_str!("profiles/cfl.json")),
    ("mrf", include_str!("profiles/mrf.json")),
    ("raw", include_str!("profiles/raw.json")),
    ("images", include_str!("profiles/images.json")),
    ("dicom", include_str!("profiles/dicom.json")),
    ("layout_only", include_str!("profiles/layout_only.json")),
];

fn load() -> Result<Table> {
    let mut t = Table {
        profiles: vec![],
        refusals: vec![],
    };
    for (name, text) in FILES {
        let root =
            py_json::parse(text).map_err(|e| Error::Value(format!("profiles/{name}.json: {e}")))?;
        let mut f = Fields::new(&root, name)?;
        for p in array(f.req("profiles")?, name)? {
            t.profiles.push(
                from_value(p).map_err(|e| Error::Value(format!("profiles/{name}.json: {e}")))?,
            );
        }
        f.finish()?;
    }
    let root = py_json::parse(include_str!("profiles/refusals.json"))?;
    let mut f = Fields::new(&root, "refusals")?;
    for r in array(f.req("refusals")?, "refusals")? {
        t.refusals.push(refusal(r)?);
    }
    f.finish()?;
    for (i, p) in t.profiles.iter().enumerate() {
        let dup = t.profiles[..i].iter().any(|q| q.key == p.key)
            || t.refusals.iter().any(|r| r.key == p.key);
        if dup {
            return bad(&p.key, "listed twice in profiles/");
        }
    }
    Ok(t)
}

pub fn table() -> Result<&'static Table> {
    static T: OnceLock<std::result::Result<Table, String>> = OnceLock::new();
    T.get_or_init(|| load().map_err(|e| e.to_string()))
        .as_ref()
        .map_err(|e| Error::Value(e.clone()))
}

pub fn keys() -> Vec<&'static str> {
    table().map_or(vec![], |t| {
        t.profiles.iter().map(|p| p.key.as_str()).collect()
    })
}

pub fn profile_for(key: &str) -> Result<&'static Profile> {
    let t = table()?;
    if let Some(p) = t.profiles.iter().find(|p| p.key == key) {
        return Ok(p);
    }
    if let Some(r) = t.refusals.iter().find(|r| r.key == key) {
        return Err(Error::Value(format!(
            "{key}: {} by name: {}",
            r.outcome, r.reason
        )));
    }
    Err(Error::Value(format!(
        "no dataset profile {key:?}; known profiles: [{}]. A dataset needs an entry under manifest/profiles/ before its tree can be indexed",
        keys().join(", ")
    )))
}
