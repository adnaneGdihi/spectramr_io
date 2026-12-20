//! The naming rule a split applies to file names to find a patient.
//!
//! `release` (the default) reads a patient only off a name that is exactly the M4Raw release
//! form `<10 digits>_<T1|T2|FLAIR|GRE><2 digits>`; any other name stays a BIDS label or a file.
//! `m4raw` is the rule of `dataset_type: m4raw`: every record's name must parse as
//! `<patient>_<contrast><NN>` (`2022061001_PD01` and `123_T101` do) and one that does not
//! raises, since an unparsed file would be its own patient and split from the rest of its own.

use super::super::core::error::{Error, Result};
use super::super::core::m4raw_split::parse_file_id;
use super::super::core::names::{List, Names};
use super::super::core::pyrepr::py_str;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Naming {
    #[default]
    Release,
    M4raw,
}

impl Naming {
    pub const NAMES: [&'static str; 2] = ["release", "m4raw"];
    const ALL: [Naming; 2] = [Naming::Release, Naming::M4raw];
    const TABLE: Names<Naming> = Names::parallel(
        &Self::NAMES,
        &Self::ALL,
        "unknown naming rule {name:?}; expected one of {legal}",
        List::Brackets,
    );

    pub fn parse(name: &str) -> Result<Naming> {
        Ok(Self::TABLE.parse(name)?)
    }

    /// `None` is the default rule.
    pub fn parse_opt(name: Option<&str>) -> Result<Naming> {
        name.map_or(Ok(Naming::default()), Naming::parse)
    }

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
pub(super) fn stem(name: &str) -> &str {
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

/// `m4raw_patient`: the patient of a name that must follow `<patient>_<contrast><NN>`.
fn m4raw_patient(name: &str) -> Result<&str> {
    let stem = stem(name);
    let id = parse_file_id(stem);
    if id.contrast.is_empty() || id.repetition.is_empty() {
        return Err(Error::Value(format!(
            "M4Raw file {} is not named '<patient>_<contrast><NN>' (e.g. 2022061003_T101), so \
             its patient is unknown and the split cannot keep that patient on one side; rename \
             or drop the file.",
            py_str(stem)
        )));
    }
    Ok(&stem[..id.subject.len()])
}

impl Naming {
    /// The patient `name` declares under this rule: `None` when the rule reads none off it, an
    /// error when `m4raw` cannot parse it (a record with no file name is one).
    pub(super) fn patient<'a>(self, name: Option<&'a str>) -> Result<Option<&'a str>> {
        match self {
            Naming::Release => Ok(name.and_then(release_patient)),
            Naming::M4raw => m4raw_patient(name.unwrap_or("")).map(Some),
        }
    }
}
