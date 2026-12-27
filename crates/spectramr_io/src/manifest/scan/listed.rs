//! A manifest from an explicit list instead of a scan: `from_files` for a file list (inference
//! inputs) and `from_pairs` for input/target pairs. A row is a `Record` object, read by the
//! same strict table as a manifest's own rows; `id` defaults to the path, and the builder
//! measures `size_bytes` and `mtime_ns` from the file, so a caller may not declare them. A row of a
//! `dicom` profile names a folder and, when it holds several volumes, the volume; `volume`,
//! `n_slices` and `field_strength` are filled from the headers.

use super::super::super::core::error::{Error, Result};
use super::super::super::core::py_json::Value;
use super::super::filter::stamp;
use super::super::model::{Builder, Manifest};
use super::super::pairing::{Declared, declared};
use super::super::profile::Profile;
use super::super::record::Record;
use super::super::scan_kind::{Scan, ScanKind};
use super::super::strict::bad;
use super::super::validate::check_path;
use super::measure::{TARGET_VOLUME, check_extension, has, measure, uint};
use super::walk::{Found, Tree, stat};
use super::{assemble, check_root, dicom};
use std::collections::HashMap;
use std::path::Path;

#[derive(Clone, Copy, PartialEq)]
enum Shape {
    Files,
    Pairs,
}

const TARGET_KEYS: [&str; 3] = ["target_path", "target_contrast", "pairing_status"];
const MEASURED: [&str; 2] = ["size_bytes", "mtime_ns"];

/// The row as a `Record`, with the files it names measured into `found`.
fn prepare(
    root: &Path,
    row: Value,
    i: usize,
    (shape, scan): (Shape, &Scan),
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
    if shape == Shape::Files && has(&items, TARGET_VOLUME) {
        return bad(
            &format!("{at}.{TARGET_VOLUME}"),
            "a file list carries no targets; build pairs instead",
        );
    }
    let path = match items.iter().find(|(n, _)| n == "path") {
        Some((_, Value::Str(p))) => p.clone(),
        _ => return bad(&format!("{at}.path"), "required string key is missing"),
    };
    check_path(&path, &format!("{at}.path"))?;
    let (id, size, mtime_ns) = measure(root, &path, &mut items, (scan, &at), found)?;
    items.retain(|(n, v)| !(n == "id" && *v == Value::Null));
    if !has(&items, "id") {
        items.push(("id".to_owned(), Value::Str(id)));
    }
    items.push(("size_bytes".to_owned(), uint(size)));
    items.push(("mtime_ns".to_owned(), uint(mtime_ns)));
    let mut r = Record::from_value(Value::Obj(items), &|| at.clone())?;
    if let Some(t) = &r.target_path {
        check_path(t, &format!("{at}.target_path"))?;
        if let ScanKind::Dicom { .. } = scan.kind {
            let u = dicom::unit(root, t, r.target_volume.as_deref())?;
            r.target_volume = Some(u.volume);
            found.extend(u.files);
        } else {
            check_extension(t, scan.ext(), &format!("{at}.target_path"))?;
            found.push(stat(root, t)?);
        }
    }
    Ok(r)
}

fn manifest(
    root: &Path,
    profile: &Profile,
    rows: Vec<Value>,
    shape: Shape,
    (created_utc, relocatable): (&str, bool),
    filter: Option<Value>,
) -> Result<Manifest> {
    check_root(root)?;
    if rows.is_empty() {
        return Err(Error::Value(
            "a manifest from a list needs at least one row".into(),
        ));
    }
    let mut found = Vec::new();
    let records = rows
        .into_iter()
        .enumerate()
        .map(|(i, r)| prepare(root, r, i, (shape, &profile.scan), &mut found))
        .collect::<Result<Vec<_>>>()?;
    found.sort_unstable_by(|a, b| a.rel.cmp(&b.rel));
    found.dedup_by(|a, b| a.rel == b.rel);
    let dataset = profile.dataset()?;
    let builder = match shape {
        Shape::Files => Builder::FromFiles,
        Shape::Pairs => Builder::FromPairs,
    };
    if shape == Shape::Pairs {
        check_pairs(&records, declared(&dataset)?)?;
    }
    let mut m = assemble(
        root,
        profile,
        dataset,
        records,
        Tree {
            files: &found,
            exclude: &[],
        },
        (builder, created_utc),
        relocatable,
    )?;
    if let Some(f) = filter {
        stamp(&mut m, f)?;
    }
    Ok(m)
}

/// A target is not its own input; a profile that declares a pairing restricts the contrasts and
/// the status to what it names.
fn check_pairs(records: &[Record], pairing: Option<Declared>) -> Result<()> {
    let reuse = pairing.as_ref().is_some_and(|p| p.reuse);
    let mut users: HashMap<(&str, Option<&str>), usize> = HashMap::new();
    for (i, r) in records.iter().enumerate() {
        let at = format!("records[{i}]");
        let (Some(t), Some(tc), Some(st)) = (&r.target_path, &r.target_contrast, &r.pairing_status)
        else {
            return bad(
                &at,
                "a pair names target_path, target_contrast and pairing_status",
            );
        };
        let volume = r.target_volume.as_deref();
        if *t == r.path && volume == r.volume.as_deref() {
            return bad(&at, format!("target_path {t:?} is the input itself"));
        }
        if let (false, Some(prev)) = (reuse, users.insert((t.as_str(), volume), i)) {
            return bad(
                &format!("{at}.target_path"),
                format!(
                    "{t:?} is also the target of records[{prev}]; the profile does not declare pairing.target_reuse"
                ),
            );
        }
        let Some(Declared {
            inputs,
            targets,
            status,
            ..
        }) = &pairing
        else {
            continue;
        };
        if !status.contains(st) {
            return bad(
                &format!("{at}.pairing_status"),
                format!("{st:?} is not one of {status:?}"),
            );
        }
        let Some(p) = inputs.iter().position(|c| *c == r.contrast) else {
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
        None,
    )
}

/// `from_files` for rows that are the cut of a larger scan: `filter` is the `generated.filter`
/// block that says which cut, checked strictly and stamped into the manifest and its digest.
pub fn from_files_filtered(
    root: &Path,
    profile: &Profile,
    rows: Vec<Value>,
    created_utc: &str,
    relocatable: bool,
    filter: Value,
) -> Result<Manifest> {
    manifest(
        root,
        profile,
        rows,
        Shape::Files,
        (created_utc, relocatable),
        Some(filter),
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
        None,
    )
}
