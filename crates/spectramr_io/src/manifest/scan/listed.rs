//! A manifest from an explicit list instead of a scan: `from_files` for a file list (inference
//! inputs) and `from_pairs` for input/target pairs. A row is a `Record` object, read by the
//! same strict table as a manifest's own rows; `id` defaults to the path, and the builder
//! measures `size_bytes` and `mtime_ns` from the file, so a caller may not declare them.

use super::super::super::core::error::{Error, Result};
use super::super::super::core::py_json::Value;
use super::super::model::Manifest;
use super::super::pairing::list;
use super::super::profile::Profile;
use super::super::record::Record;
use super::super::strict::{bad, strings};
use super::super::validate::check_path;
use super::walk::{Found, stat};
use super::{assemble, check_root};
use std::collections::HashMap;
use std::path::Path;

#[derive(Clone, Copy, PartialEq)]
enum Shape {
    Files,
    Pairs,
}

const TARGET_KEYS: [&str; 3] = ["target_path", "target_contrast", "pairing_status"];
const MEASURED: [&str; 2] = ["size_bytes", "mtime_ns"];

fn uint(n: u64) -> Value {
    Value::Num(n as f64, n.to_string())
}

/// A path whose extension is outside the profile's `layout.files.extension_set` is refused;
/// a profile that declares no set restricts nothing.
fn check_extension(path: &str, set: &[String], at: &str) -> Result<()> {
    let low = path.to_ascii_lowercase();
    if set.is_empty() || set.iter().any(|e| low.ends_with(&e.to_ascii_lowercase())) {
        return Ok(());
    }
    bad(at, format!("{path:?} has no extension of {set:?}"))
}

fn has(items: &[(String, Value)], key: &str) -> bool {
    items.iter().any(|(k, v)| k == key && *v != Value::Null)
}

/// The row as a `Record`, with the files it names measured into `found`.
fn prepare(
    root: &Path,
    row: Value,
    i: usize,
    (shape, ext): (Shape, &[String]),
    found: &mut Vec<Found>,
) -> Result<Record> {
    let at = format!("records[{i}]");
    let Value::Obj(mut items) = row else {
        return bad(&at, "expected an object");
    };
    if let Some(k) = MEASURED.iter().find(|k| items.iter().any(|(n, _)| n == *k)) {
        return bad(
            &format!("{at}.{k}"),
            "is measured from the file, not declared",
        );
    }
    for k in TARGET_KEYS {
        match (shape, has(&items, k)) {
            (Shape::Files, true) => {
                return bad(
                    &format!("{at}.{k}"),
                    "a file list carries no targets; build pairs instead",
                );
            }
            (Shape::Pairs, false) => return bad(&format!("{at}.{k}"), "a pair names it"),
            _ => {}
        }
    }
    let path = match items.iter().find(|(n, _)| n == "path") {
        Some((_, Value::Str(p))) => p.clone(),
        _ => return bad(&format!("{at}.path"), "required string key is missing"),
    };
    check_path(&path, &format!("{at}.path"))?;
    check_extension(&path, ext, &format!("{at}.path"))?;
    let file = stat(root, &path)?;
    items.retain(|(n, v)| !(n == "id" && *v == Value::Null));
    if !has(&items, "id") {
        items.push(("id".to_owned(), Value::Str(path)));
    }
    items.push(("size_bytes".to_owned(), uint(file.size)));
    items.push(("mtime_ns".to_owned(), uint(file.mtime_ns)));
    found.push(file);
    let r = Record::from_value(Value::Obj(items), &|| at.clone())?;
    if let Some(t) = &r.target_path {
        check_path(t, &format!("{at}.target_path"))?;
        check_extension(t, ext, &format!("{at}.target_path"))?;
        found.push(stat(root, t)?);
    }
    Ok(r)
}

fn manifest(
    root: &Path,
    profile: &Profile,
    rows: Vec<Value>,
    shape: Shape,
    (created_utc, relocatable): (&str, bool),
) -> Result<Manifest> {
    check_root(root)?;
    if rows.is_empty() {
        return Err(Error::Value(
            "a manifest from a list needs at least one row".into(),
        ));
    }
    let mut found = Vec::new();
    let layout = profile.layout()?;
    let ext = layout
        .get("files.extension_set")
        .map_or(Ok(vec![]), |v| strings(v, "extension_set"))?;
    let records = rows
        .into_iter()
        .enumerate()
        .map(|(i, r)| prepare(root, r, i, (shape, &ext), &mut found))
        .collect::<Result<Vec<_>>>()?;
    found.sort_unstable_by(|a, b| a.rel.cmp(&b.rel));
    found.dedup_by(|a, b| a.rel == b.rel);
    let dataset = profile.dataset()?;
    if shape == Shape::Pairs {
        check_pairs(&records, &dataset)?;
    }
    assemble(
        root,
        profile,
        dataset,
        records,
        &found,
        created_utc,
        relocatable,
    )
}

/// Each target is used once and is not its own input; a profile that declares a pairing
/// restricts the contrasts and the status to what it names.
fn check_pairs(records: &[Record], dataset: &Value) -> Result<()> {
    let (inputs, targets, status) = (
        list(dataset, "input_contrasts")?,
        list(dataset, "target_contrasts")?,
        list(dataset, "status_values")?,
    );
    let mut used: HashMap<&str, &str> = HashMap::new();
    for (i, r) in records.iter().enumerate() {
        let at = format!("records[{i}]");
        let (Some(t), Some(tc), Some(st)) = (&r.target_path, &r.target_contrast, &r.pairing_status)
        else {
            return bad(
                &at,
                "a pair names target_path, target_contrast and pairing_status",
            );
        };
        if *t == r.path {
            return bad(&at, format!("target_path {t:?} is the input itself"));
        }
        if let Some(first) = used.insert(t, &r.id) {
            return bad(
                &at,
                format!("target {t:?} is already the target of record {first:?}"),
            );
        }
        if !status.is_empty() && !status.contains(st) {
            return bad(
                &format!("{at}.pairing_status"),
                format!("{st:?} is not one of {status:?}"),
            );
        }
        let Some(p) = inputs.iter().position(|c| *c == r.contrast) else {
            if inputs.is_empty() {
                continue;
            }
            return bad(
                &format!("{at}.contrast"),
                format!(
                    "{:?} is not an input contrast of the profile: {inputs:?}",
                    r.contrast
                ),
            );
        };
        if targets.get(p) != Some(tc) {
            return bad(
                &format!("{at}.target_contrast"),
                format!(
                    "{tc:?} does not pair with {:?}; the profile pairs it with {:?}",
                    r.contrast,
                    targets.get(p)
                ),
            );
        }
    }
    Ok(())
}

/// A manifest of the files `rows` name, under `root`, as dataset `profile` describes them.
pub fn from_files(
    root: &Path,
    profile: &Profile,
    rows: Vec<Value>,
    created_utc: &str,
    relocatable: bool,
) -> Result<Manifest> {
    manifest(
        root,
        profile,
        rows,
        Shape::Files,
        (created_utc, relocatable),
    )
}

/// A manifest of input/target pairs: every row names `target_path`, `target_contrast` and
/// `pairing_status`.
pub fn from_pairs(
    root: &Path,
    profile: &Profile,
    rows: Vec<Value>,
    created_utc: &str,
    relocatable: bool,
) -> Result<Manifest> {
    manifest(
        root,
        profile,
        rows,
        Shape::Pairs,
        (created_utc, relocatable),
    )
}
