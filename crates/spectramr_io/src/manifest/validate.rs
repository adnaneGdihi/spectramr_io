//! What a well-typed manifest still has to satisfy: unique ids, paths that stay under the data
//! root, no pickle or archive as a record, hints the split can parse, counts that match the rows.

use super::super::core::error::{Error, Result};
use super::super::splits::side;
use super::model::Manifest;
use super::strict::{bad, opt_uint};
use std::collections::HashSet;

/// Why a file of this name is refused as a manifest or a record, or `None`. The one owner of
/// the refusal sentence for a pickle and for an archive.
pub fn refused_suffix(name: &str) -> Option<&'static str> {
    let ends = |suf: &str| {
        name.len() >= suf.len()
            && name.as_bytes()[name.len() - suf.len()..].eq_ignore_ascii_case(suf.as_bytes())
    };
    if ends(".pkl") || ends(".pickle") {
        Some("a pickle is refused; regenerate the data as a supported format")
    } else if ends(".zip") {
        Some("an unextracted zip is refused; extract it and index the files")
    } else {
        None
    }
}

/// `path` as a record path: relative, under the root, and a file the readers open directly.
pub fn check_path(path: &str, what: &str) -> Result<()> {
    let at = || format!("{what} {path:?}");
    if path.is_empty() || path.starts_with('/') || path.contains('\\') || path.contains('\0') {
        return bad(
            &at(),
            "must be a relative path with '/' separators, below data_root",
        );
    }
    if path.split('/').any(|c| matches!(c, "" | "." | "..")) {
        return bad(
            &at(),
            "escapes data_root or has an empty component ('..', '.', '//')",
        );
    }
    match refused_suffix(path) {
        Some(why) => bad(&at(), why),
        None => Ok(()),
    }
}

fn count(m: &Manifest, key: &str) -> Result<Option<u64>> {
    m.dataset
        .get(&format!("counts.{key}"))
        .map_or(Ok(None), |v| opt_uint(v, key))
}

/// The rules over the rows and the data root; the digest is the reader's to check.
pub fn validate_rows(m: &Manifest) -> Result<()> {
    if !m.data_root.is_empty() && !m.data_root.starts_with('/') {
        return bad(
            "data_root",
            format!("{:?} is neither absolute nor ''", m.data_root),
        );
    }
    let mut ids = HashSet::with_capacity(m.records.len());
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
        if r.target_volume.is_some() && r.target_path.is_none() {
            return bad(
                &format!("records[{i}].target_volume"),
                "names a volume of no target_path",
            );
        }
        if let Some(h) = &r.split_hint {
            side::NAMES
                .parse_after(&format!("records[{i}].split_hint"), h)
                .map_err(|e| Error::Value(e.to_string()))?;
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
    super::filter::check_rules(m)
}
