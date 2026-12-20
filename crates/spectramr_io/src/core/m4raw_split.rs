//! M4Raw file names and the repetition groups of a split directory: `<subject>_<contrast><NN>.h5`.
//!
//! `parse_file_id` is `parse_m4raw_file_id` of the owner and `group_split` its `nex_averaging`
//! walker. A repetition's place in its group is its parsed number, not its size or the order the
//! directory lists it: staging reorders by size, and a size order serves the wrong input.
//!
//! Pinned difference: the two repetition characters must be ASCII digits; Python's `str.isdigit`
//! also accepts other Unicode digits (`"²"`), which parse here as no repetition.

use super::error::Error;
use std::collections::HashMap;
use std::path::Path;

/// The repetition number of an average; M4Raw numbers its acquisitions from `01`.
pub const AVERAGE_REPETITION: &str = "00";
const DIGITS: usize = 2;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FileId {
    pub subject: String,
    pub contrast: String,
    pub repetition: String,
}

/// Contrasts of the M4Raw release (`M4RAW_CONTRASTS` plus GRE, which the release ships alike).
const RELEASE_CONTRASTS: [&str; 4] = ["T1", "T2", "FLAIR", "GRE"];

impl FileId {
    /// The patient when the name is exactly the release form `<10 ASCII digits>_<contrast><NN>`:
    /// `parse_file_id` also parses fastMRI and BIDS names, which are not patients here.
    pub fn release_patient(&self) -> Option<&str> {
        let ten_digits =
            self.subject.len() == 10 && self.subject.bytes().all(|b| b.is_ascii_digit());
        (ten_digits
            && !self.repetition.is_empty()
            && RELEASE_CONTRASTS.contains(&self.contrast.as_str()))
        .then_some(self.subject.as_str())
    }
}

/// One `(subject, contrast)` and its file names, ascending by repetition.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Group {
    pub subject: String,
    pub contrast: String,
    pub files: Vec<String>,
}

#[derive(Debug)]
pub enum SplitError {
    /// `FileNotFoundError`: no `.h5` file directly in the directory.
    NoFiles(String),
    Other(Error),
}

fn id(subject: &str, contrast: &str, repetition: &str) -> FileId {
    FileId {
        subject: subject.into(),
        contrast: contrast.into(),
        repetition: repetition.into(),
    }
}

/// `(subject, contrast, repetition)`; a name that does not parse is its own subject with the other
/// two empty, so an unparsed file never merges into a patient.
pub fn parse_file_id(file_id: &str) -> FileId {
    let n = file_id.chars().count();
    if n <= DIGITS {
        return id(file_id, "", "");
    }
    let cut = file_id.char_indices().nth(n - DIGITS).map_or(0, |(i, _)| i);
    let (group, repetition) = file_id.split_at(cut);
    if !repetition.bytes().all(|b| b.is_ascii_digit()) {
        return id(file_id, "", "");
    }
    match group.rfind('_') {
        Some(i) if i > 0 => id(&group[..i], &group[i + 1..], repetition),
        _ => id(group, "", repetition),
    }
}

/// The name of `*.h5` without its suffix (`Path.stem`).
fn stem(name: &str) -> &str {
    if name == ".h5" {
        name
    } else {
        &name[..name.len() - 3]
    }
}

fn names(dir: &Path) -> Result<Vec<String>, SplitError> {
    let read = match std::fs::read_dir(dir) {
        Ok(r) => r,
        Err(e)
            if matches!(
                e.kind(),
                std::io::ErrorKind::NotFound | std::io::ErrorKind::NotADirectory
            ) =>
        {
            return Err(SplitError::NoFiles(dir.display().to_string()));
        }
        Err(e) => {
            return Err(SplitError::Other(Error::Io(format!(
                "{}: {e}",
                dir.display()
            ))));
        }
    };
    let mut out = Vec::new();
    for entry in read {
        let entry = entry.map_err(|e| SplitError::Other(Error::Io(e.to_string())))?;
        let name = entry.file_name().into_string().map_err(|n| {
            SplitError::Other(Error::Value(format!("{n:?} is not a UTF-8 file name")))
        })?;
        if name.ends_with(".h5") {
            out.push(name);
        }
    }
    out.sort_unstable();
    Ok(out)
}

/// Groups of `dir` in the order their first file sorts by name, each ascending by repetition.
/// A name that does not parse, or that is an average, raises. Reads names only.
pub fn group_split(dir: &Path) -> Result<Vec<Group>, SplitError> {
    let files = names(dir)?;
    if files.is_empty() {
        return Err(SplitError::NoFiles(dir.display().to_string()));
    }
    let bad = |m: String| SplitError::Other(Error::Value(m));
    let mut at: HashMap<(String, String), usize> = HashMap::new();
    let mut groups: Vec<(Group, Vec<String>)> = Vec::new();
    for name in files {
        let FileId {
            subject,
            contrast,
            repetition,
        } = parse_file_id(stem(&name));
        if contrast.is_empty() {
            return Err(bad(format!("{name} is not <subject>_<contrast><NN>.h5")));
        }
        if repetition == AVERAGE_REPETITION {
            return Err(bad(format!(
                "{name} is already an average; pass the acquired split"
            )));
        }
        let i = *at
            .entry((subject.clone(), contrast.clone()))
            .or_insert_with(|| {
                groups.push((
                    Group {
                        subject,
                        contrast,
                        files: Vec::new(),
                    },
                    Vec::new(),
                ));
                groups.len() - 1
            });
        groups[i].0.files.push(name);
        groups[i].1.push(repetition);
    }
    Ok(groups
        .into_iter()
        .map(|(mut g, reps)| {
            let mut order: Vec<usize> = (0..reps.len()).collect();
            order.sort_by(|&a, &b| (&reps[a], &g.files[a]).cmp(&(&reps[b], &g.files[b])));
            g.files = order
                .into_iter()
                .map(|i| std::mem::take(&mut g.files[i]))
                .collect();
            g
        })
        .collect())
}
