//! What a listed row leaves to its files (`listed.rs`): the size and time of a file, and for a DICOM
//! folder also the volume, the slice count and the field strength its headers give.

use super::super::super::core::error::Result;
use super::super::super::core::py_json::Value;
use super::super::scan_kind::{Scan, ScanKind};
use super::super::strict::bad;
use super::dicom;
use super::walk::{Ext, Found, stat};
use std::path::Path;

pub const TARGET_VOLUME: &str = "target_volume";
pub fn uint(n: u64) -> Value {
    Value::Num(n as f64, n.to_string())
}

/// A path whose extension is outside the scan's set is refused, as the scan would not match it.
pub fn check_extension(path: &str, ext: Ext, at: &str) -> Result<()> {
    if ext.strip(path).is_some() {
        return Ok(());
    }
    bad(at, format!("{path:?} has no extension of {:?}", ext.set))
}

fn text<'a>(items: &'a [(String, Value)], key: &str) -> Option<&'a str> {
    items.iter().find_map(|(k, v)| match v {
        Value::Str(s) if k == key => Some(s.as_str()),
        _ => None,
    })
}

/// Fills `key` when the row leaves it out; a declared value that differs raises.
fn fill(items: &mut Vec<(String, Value)>, key: &str, v: Value, at: &str) -> Result<()> {
    match items.iter().find(|(k, x)| k == key && *x != Value::Null) {
        Some((_, have)) if *have != v => bad(
            &format!("{at}.{key}"),
            format!("{have:?} is declared, but the headers give {v:?}"),
        ),
        Some(_) => Ok(()),
        None => {
            items.retain(|(k, _)| k != key);
            items.push((key.to_owned(), v));
            Ok(())
        }
    }
}

/// What the row's files say: its default id, size and latest change.
pub fn measure(
    root: &Path,
    path: &str,
    items: &mut Vec<(String, Value)>,
    (scan, at): (&Scan, &str),
    found: &mut Vec<Found>,
) -> Result<(String, u64, u64)> {
    if !matches!(scan.kind, ScanKind::Dicom { .. }) {
        for k in ["volume", TARGET_VOLUME] {
            if has(items, k) {
                return bad(
                    &format!("{at}.{k}"),
                    "names a volume of a DICOM folder; the files of this profile hold one each",
                );
            }
        }
        check_extension(path, scan.ext(), &format!("{at}.path"))?;
        let file = stat(root, path)?;
        let out = (path.to_owned(), file.size, file.mtime_ns);
        found.push(file);
        return Ok(out);
    }
    let u = dicom::unit(root, path, text(items, "volume"))?;
    let (size, mtime_ns) = u.measured();
    fill(items, "volume", Value::Str(u.volume), at)?;
    fill(items, "n_slices", uint(u.n_slices), at)?;
    if let Some(b0) = u.field_strength {
        fill(items, "field_strength", Value::Num(b0, b0.to_string()), at)?;
    }
    found.extend(u.files);
    Ok((u.id, size, mtime_ns))
}

pub fn has(items: &[(String, Value)], key: &str) -> bool {
    items.iter().any(|(k, v)| k == key && *v != Value::Null)
}
