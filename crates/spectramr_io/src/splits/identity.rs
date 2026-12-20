//! The one resolver of the identity a record is split on, and where it came from.
//!
//! Precedence: a subject field (`subject_id`, `patient_id`, `subject`; first non-empty), then a
//! BIDS `sub-<alnum>` label in the file name, then the M4Raw release name
//! `<10 digits>_<T1|T2|FLAIR|GRE><2 digits>` (the patient is the leading digits), then the file
//! (`relative_path`, `primary_path`, `file_id`, `path`, `file`, `input`; first non-empty). The
//! first three follow `record_split_identity`; the M4Raw rung is new here (gan_mri #4750: M4Raw
//! files were split by file, so one patient's contrasts straddled train and val). Only a name
//! that is exactly the release form is a patient (`FileId::release_patient`).
//!
//! A subject field that names neither the release patient, the file stem nor the file name
//! raises. One equal to the stem or the name is no declaration, so the release name decides.

use super::super::core::error::{Error, Result};
use super::super::core::fxhash::FxMap;
use super::super::core::m4raw_split::parse_file_id;
use super::super::core::names::{List, Names};
use super::super::core::pyrepr::py_str;

/// The record columns: the nine identity fields (subject keys first), then the columns the
/// split strategies read. A name's position is its column slot.
pub const KEY_NAMES: [&str; 13] = [
    "subject_id",
    "patient_id",
    "subject",
    "relative_path",
    "primary_path",
    "file_id",
    "path",
    "file",
    "input",
    "site",
    "input_contrast",
    "target_contrast",
    "split_hint",
];
/// The first slots are the identity fields.
pub const IDENTITY_FIELDS: usize = 9;
pub const SITE: usize = 9;
pub const INPUT_CONTRAST: usize = 10;
pub const TARGET_CONTRAST: usize = 11;
pub const SPLIT_HINT: usize = 12;
const SLOTS: [usize; 13] = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12];
/// Column key to slot; a key that is no column is refused with the legal list.
pub const KEYS: Names<usize> = Names::parallel(
    &KEY_NAMES,
    &SLOTS,
    "{name:?} is not a record column; expected one of {legal}",
    List::Brackets,
);

/// The identity fields of one record; an absent or empty value is not a declaration.
#[derive(Clone, Copy, Debug, Default)]
pub struct Fields<'a> {
    pub subject_id: Option<&'a str>,
    pub patient_id: Option<&'a str>,
    pub subject: Option<&'a str>,
    pub relative_path: Option<&'a str>,
    pub primary_path: Option<&'a str>,
    pub file_id: Option<&'a str>,
    pub path: Option<&'a str>,
    pub file: Option<&'a str>,
    pub input: Option<&'a str>,
}

fn non_empty<'a>(fields: impl IntoIterator<Item = Option<&'a str>>) -> Option<&'a str> {
    fields.into_iter().flatten().find(|s| !s.is_empty())
}

impl<'a> Fields<'a> {
    /// The first non-empty subject field and its key.
    fn subject(&self) -> Option<(&'static str, &'a str)> {
        let named = [self.subject_id, self.patient_id, self.subject];
        (0..3).find_map(|i| non_empty([named[i]]).map(|v| (KEY_NAMES[i], v)))
    }

    pub fn file(&self) -> Option<&'a str> {
        non_empty([
            self.relative_path,
            self.primary_path,
            self.file_id,
            self.path,
            self.file,
            self.input,
        ])
    }
}

/// The record columns of `rows()` records; an unset column is all absent.
#[derive(Default)]
pub struct Columns<'a> {
    n: Option<usize>,
    cols: [Option<Vec<Option<&'a str>>>; 13],
}

impl<'a> Columns<'a> {
    /// Sets the column `key`; an unknown key or a length unlike the other columns raises.
    pub fn set(&mut self, key: &str, col: Vec<Option<&'a str>>) -> Result<()> {
        let slot = KEYS.parse(key)?;
        self.set_checked(key, col.len())?;
        self.cols[slot] = Some(col);
        Ok(())
    }

    fn set_checked(&mut self, key: &str, len: usize) -> Result<()> {
        match self.n {
            Some(n) if n != len => Err(Error::Value(format!(
                "column {key:?} has {len} entries but the other columns have {n}"
            ))),
            _ => {
                self.n = Some(len);
                Ok(())
            }
        }
    }

    pub fn rows(&self) -> usize {
        self.n.unwrap_or(0)
    }

    /// Notes that column `key` has `n` entries without keeping them: a column no step reads.
    pub fn set_len(&mut self, key: &str, n: usize) -> Result<()> {
        let slot = KEYS.parse(key)?;
        self.set_checked(key, n)?;
        self.cols[slot] = None;
        Ok(())
    }

    /// The number of records, which at least one column must have given.
    pub fn rows_required(&self) -> Result<usize> {
        self.n.ok_or_else(|| {
            Error::Value("no column given, so the number of records is unknown".into())
        })
    }

    /// Column `slot`, or None when it was not set.
    pub fn column(&self, slot: usize) -> Option<&[Option<&'a str>]> {
        self.cols[slot].as_deref()
    }

    /// The columns of `n` records from a source: each column a step reads (`wanted[slot]`) as
    /// `source` gives it, every other one noted by its length alone. A key `source` lacks is
    /// unread.
    pub fn from_source(
        n: usize,
        wanted: &[bool; KEY_NAMES.len()],
        mut source: impl FnMut(&str) -> Option<Vec<Option<&'a str>>>,
    ) -> Result<Self> {
        let mut cols = Columns::default();
        for (slot, key) in KEY_NAMES.iter().enumerate() {
            match wanted[slot].then(|| source(key)).flatten() {
                Some(c) => cols.set(key, c)?,
                None => cols.set_len(key, n)?,
            }
        }
        Ok(cols)
    }

    /// Column `slot`, which the caller's `what` needs; raises when it was not set.
    pub fn need(&self, slot: usize, what: &str) -> Result<&[Option<&'a str>]> {
        self.column(slot)
            .ok_or_else(|| Error::Value(format!("{what} needs the column {:?}", KEY_NAMES[slot])))
    }

    pub fn row(&self, i: usize) -> Fields<'a> {
        let at = |slot: usize| self.cols[slot].as_ref().and_then(|c| c[i]);
        Fields {
            subject_id: at(0),
            patient_id: at(1),
            subject: at(2),
            relative_path: at(3),
            primary_path: at(4),
            file_id: at(5),
            path: at(6),
            file: at(7),
            input: at(8),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum Source {
    SubjectField,
    SubjectLabel,
    M4rawName,
    File,
}

impl Source {
    pub const NAMES: [&'static str; 4] = ["subject_field", "subject_label", "m4raw_name", "file"];

    pub fn as_str(self) -> &'static str {
        Self::NAMES[self as usize]
    }
}

/// `subject_id_from_name`: the first `sub-<alnum>+` not preceded by an ASCII alphanumeric.
pub(crate) fn bids_label(name: &str) -> Option<&str> {
    let b = name.as_bytes();
    name.match_indices("sub-").find_map(|(p, _)| {
        let run = name[p + 4..]
            .bytes()
            .take_while(u8::is_ascii_alphanumeric)
            .count();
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

/// The patient of `name` when its stem is exactly the M4Raw release form.
pub(super) fn release_patient(name: &str) -> Option<&str> {
    let stem = stem(name);
    parse_file_id(stem)
        .release_patient()
        .map(|p| &stem[..p.len()])
}

/// `(identity, source)` of `f`; raises when it carries no subject and no file field, or when its
/// subject field disagrees with the patient its release-form file name names.
pub(super) fn resolve<'a>(f: &Fields<'a>) -> Result<(&'a str, Source)> {
    let name = f.file();
    // `with_declared_subjects` reads the release name off `file_id` first, any file field next.
    let m4_name = non_empty([f.file_id]).or(name);
    let patient = || m4_name.and_then(release_patient);
    if let Some((key, declared)) = f.subject() {
        let (Some(p), Some(n)) = (patient(), m4_name) else {
            return Ok((declared, Source::SubjectField));
        };
        if declared == p {
            return Ok((p, Source::SubjectField));
        }
        if declared == stem(n) || declared == n {
            return Ok((p, Source::M4rawName));
        }
        return Err(Error::Value(format!(
            "record {} declares {key}={} but its file name names patient {}; set {key} to {} or \
             delete it so the name decides.",
            py_str(n),
            py_str(declared),
            py_str(p),
            py_str(p)
        )));
    }
    if let Some(label) = name.and_then(bids_label) {
        return Ok((label, Source::SubjectLabel));
    }
    if let Some(p) = patient() {
        return Ok((p, Source::M4rawName));
    }
    name.map(|n| (n, Source::File)).ok_or_else(|| {
        Error::Value(format!(
            "record carries none of the identity fields {}, so there is no identity to split on",
            List::Brackets.render(&KEY_NAMES[..IDENTITY_FIELDS])
        ))
    })
}

/// [`resolve`] over every record; an error names the record's position.
pub fn resolve_all<'a>(cols: &Columns<'a>) -> Result<Vec<(&'a str, Source)>> {
    let at = |i: usize| resolve(&cols.row(i)).map_err(|e| Error::Value(format!("record {i}: {e}")));
    (0..cols.rows()).map(at).collect()
}

/// Values numbered in first-seen order: `codes[i]` indexes `names`.
pub struct Interned<'a> {
    pub codes: Vec<u32>,
    pub names: Vec<&'a str>,
}

/// Numbers the distinct strings of `values` in first-seen order.
pub fn intern<'a>(values: impl Iterator<Item = &'a str>) -> Result<Interned<'a>> {
    let mut at: FxMap<&str, u32> = FxMap::default();
    at.reserve(values.size_hint().0 / 4 + 1);
    let mut names = Vec::new();
    let mut codes = Vec::with_capacity(values.size_hint().0);
    for v in values {
        let next = u32::try_from(at.len()).map_err(|_| {
            Error::Value("more than 2**32 distinct values in one column".to_owned())
        })?;
        let code = *at.entry(v).or_insert_with(|| {
            names.push(v);
            next
        });
        codes.push(code);
    }
    Ok(Interned { codes, names })
}

/// The split identity of every record, interned, plus the first record that has only a file.
pub struct Identities<'a> {
    pub ids: Interned<'a>,
    pub first_file_only: Option<usize>,
}

pub fn identities<'a>(cols: &Columns<'a>) -> Result<Identities<'a>> {
    let who = resolve_all(cols)?;
    let first_file_only = who.iter().position(|w| w.1 == Source::File);
    let ids = intern(who.iter().map(|w| w.0))?;
    Ok(Identities {
        ids,
        first_file_only,
    })
}
