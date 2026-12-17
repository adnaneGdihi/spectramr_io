//! What a well-typed manifest still has to satisfy: unique ids, paths that stay under the data
//! root, no pickle or archive as a record, counts and digest that match the rows.

use super::super::core::error::Result;
use super::super::core::py_json::Value;
use super::model::{Manifest, records_digest};
use super::strict::{bad, opt_uint};
use std::collections::HashSet;

/// `path` as a record path: relative, under the root, and a file the readers open directly.
pub fn check_path(path: &str, what: &str) -> Result<()> {
    let at = format!("{what} {path:?}");
    if path.is_empty() || path.starts_with('/') || path.contains('\\') || path.contains('\0') {
        return bad(
            &at,
            "must be a relative path with '/' separators, below data_root",
        );
    }
    if path.split('/').any(|c| matches!(c, "" | "." | "..")) {
        return bad(
            &at,
            "escapes data_root or has an empty component ('..', '.', '//')",
        );
    }
    let lower = path.to_ascii_lowercase();
    if lower.ends_with(".pkl") || lower.ends_with(".pickle") {
        return bad(
            &at,
            "a pickle is refused; regenerate the data as a supported format",
        );
    }
    if lower.ends_with(".zip") {
        return bad(
            &at,
            "an unextracted zip is refused; extract it and index the files",
        );
    }
    Ok(())
}

fn count(m: &Manifest, key: &str) -> Result<Option<u64>> {
    let counts = match &m.dataset {
        Value::Obj(d) => d.iter().find(|(k, _)| k == "counts").map(|(_, v)| v),
        _ => None,
    };
    match counts {
        Some(Value::Obj(c)) => c
            .iter()
            .find(|(k, _)| k == key)
            .map_or(Ok(None), |(_, v)| opt_uint(v, key)),
        _ => Ok(None),
    }
}

pub fn validate(m: &Manifest) -> Result<()> {
    if !m.data_root.is_empty() && !m.data_root.starts_with('/') {
        return bad(
            "data_root",
            format!("{:?} is neither absolute nor ''", m.data_root),
        );
    }
    let mut ids = HashSet::new();
    for (i, r) in m.records.iter().enumerate() {
        if !ids.insert(r.id.as_str()) {
            return bad(
                &format!("records[{i}]"),
                format!("duplicate record id {:?}", r.id),
            );
        }
        for (key, p) in r.paths() {
            check_path(p, &format!("records[{i}].{key}"))?;
        }
    }
    if let Some(n) = count(m, "records")?
        && n != m.records.len() as u64
    {
        return bad(
            "dataset.counts.records",
            format!("{n} but the file has {} records", m.records.len()),
        );
    }
    if let Some(n) = count(m, "subjects")? {
        let have = m
            .records
            .iter()
            .map(|r| r.subject_id.as_str())
            .collect::<HashSet<_>>()
            .len();
        if n != have as u64 {
            return bad(
                "dataset.counts.subjects",
                format!("{n} but the records name {have}"),
            );
        }
    }
    let digest = records_digest(&m.records)?;
    if digest != m.generated.records_sha256 {
        return bad(
            "generated.records_sha256",
            format!(
                "{} but the records hash to {digest}; the file was edited after it was written",
                m.generated.records_sha256
            ),
        );
    }
    Ok(())
}
