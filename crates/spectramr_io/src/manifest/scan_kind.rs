//! How a scan reads a tree: the `scan` block of a profile (`profile.rs`), strictly parsed. A kind
//! outside the table, a key it does not read and a setting it cannot apply raise with the profile.

use super::super::core::error::{Error, Result};
use super::super::core::names::{List, Names};
use super::super::core::py_json::Value;
use super::strict::{Fields, bad, string, strings};
use super::validate::check_path;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Naming {
    Fastmri,
    M4Raw,
}

/// A directory whose files share a field strength; `tag` ends their contrast names.
#[derive(Clone, Debug, PartialEq)]
pub struct DirTag {
    pub name: String,
    pub field_strength: f64,
    pub tag: String,
}

/// What the name of one folder above a DICOM series says of it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Level {
    /// A side of the split (`train`, `val`, `test`), stamped as the record's hint.
    Split,
    Subject,
    Session,
    Site,
}

const LEVELS: Names<Level> = Names::pairs(
    &[
        ("split", Level::Split),
        ("subject", Level::Subject),
        ("session", Level::Session),
        ("site", Level::Site),
    ],
    "unknown folder level {name:?}; expected one of {legal}",
    List::Brackets,
);

#[derive(Clone, Debug, PartialEq)]
pub enum ScanKind {
    /// One record per file, subject and contrast from the name.
    H5 { naming: Naming },
    /// BIDS-named NIfTI; `dirs` tag the acquisitions held in a directory by name.
    Bids { dirs: Vec<DirTag> },
    /// `<subject>/<name>_<slice>.npy`, one record per slice.
    NpySlices,
    /// `<name>.cfl` with its `<name>.hdr`.
    Cfl,
    /// Files straight under the root; the stem is the subject.
    FlatNifti,
    /// Folders of DICOM files, one record per volume; `folders` names the levels from the root down,
    /// and the folders below them are the contrast.
    Dicom { folders: Vec<Level> },
    /// One record per file; the subject is a BIDS `sub-` label in the path, else the file stem;
    /// the contrast is the parent directory.
    Files,
}

/// How the scanner reads a tree: the kind, the root-relative directories the walk does not
/// enter (a split with no ground truth), and the extensions it matches, stated once.
#[derive(Clone, Debug, PartialEq)]
pub struct Scan {
    pub kind: ScanKind,
    pub exclude: Vec<String>,
    pub(super) ext: Vec<String>,
}

#[derive(Clone, Copy)]
enum Kind {
    H5Fastmri,
    H5M4Raw,
    NpySlices,
    Cfl,
    FlatNifti,
    Bids,
    Dicom,
    Files,
}

const KINDS: Names<Kind> = Names::parallel(
    &[
        "h5_fastmri",
        "h5_m4raw",
        "npy_slices",
        "cfl",
        "flat_nifti",
        "bids",
        "dicom",
        "files",
    ],
    &[
        Kind::H5Fastmri,
        Kind::H5M4Raw,
        Kind::NpySlices,
        Kind::Cfl,
        Kind::FlatNifti,
        Kind::Bids,
        Kind::Dicom,
        Kind::Files,
    ],
    "unknown scan kind {name:?}; expected one of {legal}",
    List::Brackets,
);

fn dir_tags(v: &Value, key: &str) -> Result<Vec<DirTag>> {
    let Value::Obj(items) = v else {
        return bad(key, "dirs is an object of directory names");
    };
    items
        .iter()
        .map(|(name, t)| {
            let mut f = Fields::new(t, &format!("profile {key}.dirs.{name}"))?;
            let strength = match f.req("field_strength")? {
                Value::Num(x, _) => *x,
                _ => return bad(key, "field_strength is a number"),
            };
            let tag = string(f.req("tag")?, "tag")?.to_owned();
            f.finish()?;
            Ok(DirTag {
                name: name.clone(),
                field_strength: strength,
                tag,
            })
        })
        .collect()
}

/// Root-relative directory paths, each a legal record-style path.
fn exclude_dirs(f: &mut Fields) -> Result<Vec<String>> {
    let list = f
        .opt("exclude_dirs")?
        .map_or(Ok(vec![]), |e| strings(e, "exclude_dirs"))?;
    list.iter()
        .try_for_each(|x| check_path(x, "exclude_dirs"))?;
    Ok(list)
}

/// `layout.files.extension_set`, empty when the profile states none.
fn given_set(layout: &Value) -> Result<Vec<String>> {
    layout
        .get("files.extension_set")
        .map_or(Ok(vec![]), |e| strings(e, "extension_set"))
}

/// The extensions a scan matches: the profile's `layout.files.extension_set`, the one place a
/// profile states them. A scan that matches by extension needs at least one.
fn extension_set(layout: &Value, key: &str, kind: &str) -> Result<Vec<String>> {
    let ext = given_set(layout)?;
    if ext.is_empty() {
        return bad(
            key,
            format!("a {kind} scan matches layout.files.extension_set, which is empty"),
        );
    }
    Ok(ext)
}

/// The extension of a kind whose reader takes one format: `reads[0]`, the others its companions.
/// The layout may leave its set empty or state it; a set naming anything else is refused.
fn fixed_set(layout: &Value, key: &str, kind: &str, reads: &[&str]) -> Result<Vec<String>> {
    let given = given_set(layout)?;
    let legal = given.iter().all(|e| reads.contains(&e.as_str()));
    if !given.is_empty() && !(legal && given.iter().any(|e| e == reads[0])) {
        return bad(
            key,
            format!("a {kind} scan reads {reads:?} only; layout.files.extension_set is {given:?}"),
        );
    }
    Ok(vec![reads[0].to_owned()])
}

/// The folder levels of a `dicom` scan: each at most once, the subject always.
fn levels(v: &Value, key: &str) -> Result<Vec<Level>> {
    let names = strings(v, "folders")?;
    let out = names
        .iter()
        .map(|n| LEVELS.parse(n))
        .collect::<std::result::Result<Vec<_>, _>>()
        .map_err(|r| Error::Value(format!("profile {key}: {r}")))?;
    if !out.contains(&Level::Subject) {
        return bad(
            key,
            "folders names no subject level, so no split could be by subject",
        );
    }
    if (1..out.len()).any(|i| out[..i].contains(&out[i])) {
        return bad(key, format!("folders names a level twice: {names:?}"));
    }
    Ok(out)
}

pub(super) fn scan(v: &Value, key: &str, layout: &Value) -> Result<Scan> {
    let mut f = Fields::new(v, &format!("profile {key}.scan"))?;
    let kind = KINDS
        .parse(string(f.req("kind")?, "kind")?)
        .map_err(|r| Error::Value(format!("profile {key}: {r}")))?;
    let exclude = exclude_dirs(&mut f)?;
    let by_layout = |what| extension_set(layout, key, what);
    let (kind, ext) = match kind {
        Kind::H5Fastmri | Kind::H5M4Raw => {
            let naming = if matches!(kind, Kind::H5Fastmri) {
                Naming::Fastmri
            } else {
                Naming::M4Raw
            };
            (ScanKind::H5 { naming }, by_layout("h5")?)
        }
        Kind::NpySlices => (
            ScanKind::NpySlices,
            fixed_set(layout, key, "npy_slices", &[".npy"])?,
        ),
        Kind::Cfl => (
            ScanKind::Cfl,
            fixed_set(layout, key, "cfl", &[".cfl", ".hdr"])?,
        ),
        Kind::FlatNifti => (ScanKind::FlatNifti, by_layout("flat_nifti")?),
        Kind::Bids => {
            let dirs = f.opt("dirs")?.map_or(Ok(vec![]), |d| dir_tags(d, key))?;
            (ScanKind::Bids { dirs }, by_layout("bids")?)
        }
        Kind::Dicom => {
            if !given_set(layout)?.is_empty() {
                return bad(
                    key,
                    "a dicom scan knows a DICOM file by its content; leave layout.files.extension_set empty",
                );
            }
            let folders = levels(f.req("folders")?, key)?;
            (ScanKind::Dicom { folders }, Vec::new())
        }
        Kind::Files => {
            let ext = by_layout("files")?;
            if string(f.req("subject")?, "subject")? != "stem" {
                return bad(
                    key,
                    "a files scan reads the subject from the file stem; set subject: \"stem\"",
                );
            }
            (ScanKind::Files, ext)
        }
    };
    f.finish()?;
    Ok(Scan { kind, exclude, ext })
}
