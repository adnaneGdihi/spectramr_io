//! One split record as the Python owners (`split_utils`, `split_guard`) read it, and their rules.
//!
//! The binding turns a Python record (a path, a mapping or an object) into a [`Rec`]: every
//! identity field is its truthy `str()`, as `if record.get(key)` reads it. Two readings live here
//! and differ on purpose: `written` is `record_split_key`'s (no M4Raw rung), the key the published
//! `records_sha256` is built from; the guard's identity is `identity::resolve` (the elected owner).

use super::identity::{Fields, IDENTITY_FIELDS, Source};
use super::naming::bids_label;
use super::pytext::path_name;

/// A record of the split guard; see the module docs. `vals` follow `identity::KEY_NAMES`.
#[derive(Debug, Default, Clone)]
pub struct Rec {
    /// `str` / `PathLike` records: their text (they carry no fields).
    pub bare: Option<String>,
    pub vals: [Option<String>; IDENTITY_FIELDS],
    /// A mapping's `synthetic_seed` as text, when it is not `None`.
    pub seed: Option<String>,
    /// `str(record)` of a record that is no `dict`: the text its digest file name is cut from.
    pub name_src: Option<String>,
    /// `str(file_id)` when it is not `None` or empty, whatever its truthiness.
    pub file_id: Option<String>,
    /// Set when `file_id` is `None` or empty: how the refusal names the record.
    pub no_file_id: Option<String>,
    /// Set when the record has no subject, no file and no seed: `repr(record)[:200]`.
    pub no_identity: Option<String>,
}

fn get(vals: &[Option<String>; IDENTITY_FIELDS], i: usize) -> Option<&str> {
    vals[i].as_deref()
}

/// A file name's BIDS label, else the name itself.
fn by_name(n: &str) -> (&str, Source) {
    match bids_label(n) {
        Some(l) => (l, Source::SubjectLabel),
        None => (n, Source::File),
    }
}

impl Rec {
    pub fn fields(&self) -> Fields<'_> {
        if let Some(b) = &self.bare {
            return Fields {
                path: Some(b.as_str()),
                ..Fields::default()
            };
        }
        let v = &self.vals;
        Fields {
            subject_id: get(v, 0),
            patient_id: get(v, 1),
            subject: get(v, 2),
            relative_path: get(v, 3),
            primary_path: get(v, 4),
            file_id: get(v, 5),
            path: get(v, 6),
            file: get(v, 7),
            input: get(v, 8),
        }
    }

    /// `_file_key`: the exact file a record names, as written.
    pub fn file_key(&self) -> Option<&str> {
        self.bare.as_deref().or_else(|| self.fields().file())
    }

    /// `_identity_as_written`: the subject, else the BIDS label of the file name, else the file.
    pub fn written(&self) -> Option<(&str, Source)> {
        if let Some(b) = &self.bare {
            return Some(by_name(b));
        }
        let f = self.fields();
        match f.subject_as_written() {
            Some((_, v)) => Some((v, Source::SubjectField)),
            None => f.file().map(by_name),
        }
    }

    /// The name `records_digest` pairs with the key: a `dict`'s `relative_path` whole, else the
    /// last path component of `primary_path`, `path`, `file_id`; any other record's `str()`.
    pub fn digest_name(&self) -> String {
        if let Some(s) = self.bare.as_deref().or(self.name_src.as_deref()) {
            return path_name(s).to_owned();
        }
        let f = self.fields();
        if let Some(r) = f.relative_path.filter(|s| !s.is_empty()) {
            return r.to_owned();
        }
        [f.primary_path, f.path, f.file_id]
            .into_iter()
            .flatten()
            .find(|s| !s.is_empty())
            .map_or(String::new(), |s| path_name(s).to_owned())
    }
}
