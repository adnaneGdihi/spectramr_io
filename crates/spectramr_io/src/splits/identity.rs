//! The one resolver of the identity a record is split on, and where it came from.
//!
//! Precedence: a subject field (`subject_id`, `patient_id`, `subject`; first non-empty), then a
//! BIDS `sub-<alnum>` label in the file name, then the M4Raw release name
//! `<10 digits>_<T1|T2|FLAIR|GRE><2 digits>` (the patient is the leading digits), then the file
//! (`relative_path`, `primary_path`, `file_id`, `path`, `file`, `input`; first non-empty). The
//! first three follow `record_split_identity`; the M4Raw rung is new here (gan_mri #4750: M4Raw
//! files were split by file, so one patient's contrasts straddled train and val). Only a name
//! that is exactly the release form is a patient; digits are ASCII only.
//!
//! A subject field that names neither the release patient, the file stem nor the file name
//! raises. One equal to the stem or the name is no declaration, so the release name decides.

use super::super::core::error::{Error, Result};

/// Record keys naming a subject, strictest first.
pub const SUBJECT_KEYS: [&str; 3] = ["subject_id", "patient_id", "subject"];
/// Record keys naming a file, strictest first.
pub const FILE_KEYS: [&str; 6] = [
    "relative_path",
    "primary_path",
    "file_id",
    "path",
    "file",
    "input",
];
const FILE_ID: usize = 2;
const CONTRASTS: [&str; 4] = ["FLAIR", "GRE", "T1", "T2"];

/// The identity fields of one record; an absent or empty value is not a declaration.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Record {
    pub subjects: [Option<String>; 3],
    pub files: [Option<String>; 6],
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Source {
    SubjectField,
    SubjectLabel,
    M4rawName,
    File,
}

impl Source {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::SubjectField => "subject_field",
            Self::SubjectLabel => "subject_label",
            Self::M4rawName => "m4raw_name",
            Self::File => "file",
        }
    }
}

fn first(fields: &[Option<String>]) -> Option<(usize, &str)> {
    fields
        .iter()
        .enumerate()
        .find_map(|(i, v)| match v.as_deref() {
            Some(s) if !s.is_empty() => Some((i, s)),
            _ => None,
        })
}

/// `subject_id_from_name`: the first `sub-<alnum>+` not preceded by an ASCII alphanumeric.
pub fn bids_label(name: &str) -> Option<&str> {
    let b = name.as_bytes();
    name.match_indices("sub-").find_map(|(p, _)| {
        let tail = &name[p + 4..];
        let run = tail.bytes().take_while(u8::is_ascii_alphanumeric).count();
        let preceded = p > 0 && b[p - 1].is_ascii_alphanumeric();
        (run > 0 && !preceded).then(|| &name[p..p + 4 + run])
    })
}

/// `PurePath(name).name.split(".")[0]`.
fn stem(name: &str) -> &str {
    let last = name
        .rsplit('/')
        .find(|c| !c.is_empty() && *c != ".")
        .unwrap_or("");
    last.split('.').next().unwrap_or("")
}

/// The patient of a stem named exactly as the M4Raw release names files.
pub fn m4raw_release_patient(stem: &str) -> Option<&str> {
    let (patient, rest) = stem.split_once('_')?;
    let digits = |s: &str| s.bytes().all(|c| c.is_ascii_digit());
    let contrast = CONTRASTS.iter().find_map(|c| rest.strip_prefix(c))?;
    (patient.len() == 10 && digits(patient) && contrast.len() == 2 && digits(contrast))
        .then_some(patient)
}

fn repr(s: &str) -> String {
    format!("'{}'", s.replace('\\', "\\\\").replace('\'', "\\'"))
}

/// `(identity, source)` of `record`; raises when it carries no subject and no file field, or
/// when its subject field disagrees with the patient its release-form file name names.
pub fn resolve(record: &Record) -> Result<(String, Source)> {
    let name = first(&record.files);
    // `with_declared_subjects` reads the release name off `file_id` first, any file field next.
    let m4_name = first(&record.files[FILE_ID..=FILE_ID])
        .or(name)
        .map(|(_, n)| n);
    let patient = m4_name.and_then(|n| m4raw_release_patient(stem(n)));
    if let Some((k, declared)) = first(&record.subjects) {
        let (Some(p), Some(n)) = (patient, m4_name) else {
            return Ok((declared.to_string(), Source::SubjectField));
        };
        if declared == p {
            return Ok((p.to_string(), Source::SubjectField));
        }
        if declared == stem(n) || declared == n {
            return Ok((p.to_string(), Source::M4rawName));
        }
        let key = SUBJECT_KEYS[k];
        return Err(Error::Value(format!(
            "record {} declares {key}={} but its file name names patient {}; set {key} to {} or \
             delete it so the name decides.",
            repr(n),
            repr(declared),
            repr(p),
            repr(p)
        )));
    }
    if let Some(label) = name.and_then(|(_, n)| bids_label(n)) {
        return Ok((label.to_string(), Source::SubjectLabel));
    }
    if let Some(p) = patient {
        return Ok((p.to_string(), Source::M4rawName));
    }
    name.map(|(_, n)| (n.to_string(), Source::File))
        .ok_or_else(|| {
            Error::Value(format!(
                "record carries no subject field ({}) and no file field ({}), so there is no \
             identity to split on",
                SUBJECT_KEYS.join(", "),
                FILE_KEYS.join(", ")
            ))
        })
}

/// [`resolve`] over a table; an error names the record's position.
pub fn resolve_all(records: &[Record]) -> Result<Vec<(String, Source)>> {
    let at =
        |(i, r): (usize, &Record)| resolve(r).map_err(|e| Error::Value(format!("record {i}: {e}")));
    records.iter().enumerate().map(at).collect()
}
