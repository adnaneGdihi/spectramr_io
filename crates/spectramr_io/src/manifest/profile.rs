//! The dataset profiles: what no file says (origin, license, acquisition, roles) and how the
//! scanner reads the tree, as data under `profiles/*.json` (one file per family). A key in
//! `profiles/refusals.json` is refused or skipped by name with its reason; any other key is
//! unknown. The `dataset` and `layout` overrides are checked against the schema when read.

use super::super::core::error::{Error, Result};
use super::super::core::names::{List, Names};
use super::super::core::py_json::{self, Value};
use super::check::check_obj;
use super::defaults::{blank, merge, set_value};
use super::schema::{DATASET, LAYOUT};
use super::strict::{Fields, array, bad, string, strings};
use super::validate::check_path;
use std::sync::OnceLock;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Naming {
    Fastmri,
    M4Raw,
}

/// A directory whose files share a field strength; `tag` ends their contrast names.
#[derive(Clone, Debug, PartialEq)]
pub struct DirTag {
    pub name: String,
    pub field_strength: f64,
    pub tag: String,
}

#[derive(Clone, Debug, PartialEq)]
pub enum ScanKind {
    /// One record per file, subject and contrast from the name.
    H5 { naming: Naming },
    /// BIDS-named NIfTI; `dirs` tag the acquisitions held in a directory by name.
    Bids { dirs: Vec<DirTag> },
    /// `<subject>/<name>_<slice>.npy`, one record per slice.
    NpySlices,
    /// `<name>.cfl` with its `<name>.hdr`.
    Cfl,
    /// Files straight under the root; the stem is the subject.
    FlatNifti,
    /// One record per file; the subject is a BIDS `sub-` label in the path, else the file stem;
    /// the contrast is the parent directory.
    Files,
}

/// How the scanner reads a tree: the kind, the root-relative directories the walk does not
/// enter (a split with no ground truth), and the extensions it matches, stated once.
#[derive(Clone, Debug, PartialEq)]
pub struct Scan {
    pub kind: ScanKind,
    pub exclude: Vec<String>,
    pub(super) ext: Vec<String>,
}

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

#[derive(Clone, Copy)]
enum Kind {
    H5Fastmri,
    H5M4Raw,
    NpySlices,
    Cfl,
    FlatNifti,
    Bids,
    Files,
}

const KINDS: Names<Kind> = Names::parallel(
    &[
        "h5_fastmri",
        "h5_m4raw",
        "npy_slices",
        "cfl",
        "flat_nifti",
        "bids",
        "files",
    ],
    &[
        Kind::H5Fastmri,
        Kind::H5M4Raw,
        Kind::NpySlices,
        Kind::Cfl,
        Kind::FlatNifti,
        Kind::Bids,
        Kind::Files,
    ],
    "unknown scan kind {name:?}; expected one of {legal}",
    List::Brackets,
);

fn dir_tags(v: &Value, key: &str) -> Result<Vec<DirTag>> {
    let Value::Obj(items) = v else {
        return bad(key, "dirs is an object of directory names");
    };
    items
        .iter()
        .map(|(name, t)| {
            let mut f = Fields::new(t, &format!("profile {key}.dirs.{name}"))?;
            let strength = match f.req("field_strength")? {
                Value::Num(x, _) => *x,
                _ => return bad(key, "field_strength is a number"),
            };
            let tag = string(f.req("tag")?, "tag")?.to_owned();
            f.finish()?;
            Ok(DirTag {
                name: name.clone(),
                field_strength: strength,
                tag,
            })
        })
        .collect()
}

/// Root-relative directory paths, each a legal record-style path.
fn exclude_dirs(f: &mut Fields) -> Result<Vec<String>> {
    let list = f
        .opt("exclude_dirs")?
        .map_or(Ok(vec![]), |e| strings(e, "exclude_dirs"))?;
    list.iter()
        .try_for_each(|x| check_path(x, "exclude_dirs"))?;
    Ok(list)
}

/// `layout.files.extension_set`, empty when the profile states none.
fn given_set(layout: &Value) -> Result<Vec<String>> {
    layout
        .get("files.extension_set")
        .map_or(Ok(vec![]), |e| strings(e, "extension_set"))
}

/// The extensions a scan matches: the profile's `layout.files.extension_set`, the one place a
/// profile states them. A scan that matches by extension needs at least one.
fn extension_set(layout: &Value, key: &str, kind: &str) -> Result<Vec<String>> {
    let ext = given_set(layout)?;
    if ext.is_empty() {
        return bad(
            key,
            format!("a {kind} scan matches layout.files.extension_set, which is empty"),
        );
    }
    Ok(ext)
}

/// The extension of a kind whose reader takes one format: `reads[0]`, the others its companions.
/// The layout may leave its set empty or state it; a set naming anything else is refused.
fn fixed_set(layout: &Value, key: &str, kind: &str, reads: &[&str]) -> Result<Vec<String>> {
    let given = given_set(layout)?;
    let legal = given.iter().all(|e| reads.contains(&e.as_str()));
    if !given.is_empty() && !(legal && given.iter().any(|e| e == reads[0])) {
        return bad(
            key,
            format!("a {kind} scan reads {reads:?} only; layout.files.extension_set is {given:?}"),
        );
    }
    Ok(vec![reads[0].to_owned()])
}

fn scan(v: &Value, key: &str, layout: &Value) -> Result<Scan> {
    let mut f = Fields::new(v, &format!("profile {key}.scan"))?;
    let kind = KINDS
        .parse(string(f.req("kind")?, "kind")?)
        .map_err(|r| Error::Value(format!("profile {key}: {r}")))?;
    let exclude = exclude_dirs(&mut f)?;
    let by_layout = |what| extension_set(layout, key, what);
    let (kind, ext) = match kind {
        Kind::H5Fastmri | Kind::H5M4Raw => {
            let naming = if matches!(kind, Kind::H5Fastmri) {
                Naming::Fastmri
            } else {
                Naming::M4Raw
            };
            (ScanKind::H5 { naming }, by_layout("h5")?)
        }
        Kind::NpySlices => (
            ScanKind::NpySlices,
            fixed_set(layout, key, "npy_slices", &[".npy"])?,
        ),
        Kind::Cfl => (
            ScanKind::Cfl,
            fixed_set(layout, key, "cfl", &[".cfl", ".hdr"])?,
        ),
        Kind::FlatNifti => (ScanKind::FlatNifti, by_layout("flat_nifti")?),
        Kind::Bids => {
            let dirs = f.opt("dirs")?.map_or(Ok(vec![]), |d| dir_tags(d, key))?;
            (ScanKind::Bids { dirs }, by_layout("bids")?)
        }
        Kind::Files => {
            let ext = by_layout("files")?;
            if string(f.req("subject")?, "subject")? != "stem" {
                return bad(
                    key,
                    "a files scan reads the subject from the file stem; set subject: \"stem\"",
                );
            }
            (ScanKind::Files, ext)
        }
    };
    f.finish()?;
    Ok(Scan { kind, exclude, ext })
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

const FILES: [(&str, &str); 8] = [
    ("fastmri", include_str!("profiles/fastmri.json")),
    ("m4raw", include_str!("profiles/m4raw.json")),
    ("ulf", include_str!("profiles/ulf.json")),
    ("cfl", include_str!("profiles/cfl.json")),
    ("mrf", include_str!("profiles/mrf.json")),
    ("raw", include_str!("profiles/raw.json")),
    ("images", include_str!("profiles/images.json")),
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
