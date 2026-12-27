//! One record per volume of a DICOM folder. A volume is what `core/dicom_volumes.rs` tells apart
//! (echo, b-value, part, time point, series), under the name a dataset entry reads it by. The
//! folder's path gives the subject and the other levels the profile names; what is left of it is
//! the contrast, followed by the volume's name when the folder holds several.
//!
//! Identity: a record takes only the slice count, the field strength and the volume's name (built
//! from numbers and fixed words) from the headers. No patient, study, accession, date or free-text
//! element is read into it. The folder names are written as they are, so a tree whose folders carry
//! names must be renamed first.
//!
//! Every volume the training reader would refuse (no place in space, uneven slices, mixed series)
//! is refused here, all in one message; `exclude_dirs` leaves its folder out by name.

use super::super::super::core::dicom_source::Source;
use super::super::super::core::dicom_volumes::{Volume, all, list, one};
use super::super::super::core::error::{Error, Result};
use super::super::super::splits::side;
use super::super::record::Record;
use super::super::scan_kind::Level;
use super::walk::{Found, base, stat};
use std::collections::{BTreeSet, HashMap};
use std::path::Path;

/// The most refusals one message spells out.
const SHOWN: usize = 12;

/// One volume as a manifest describes it.
pub struct Unit {
    pub volume: String,
    pub id: String,
    pub n_slices: u64,
    pub field_strength: Option<f64>,
    /// The files that hold it, relative to the data root.
    pub files: Vec<Found>,
}

impl Unit {
    /// Total bytes and latest change of its files.
    pub fn measured(&self) -> (u64, u64) {
        let size = self.files.iter().map(|f| f.size).sum();
        let mtime = self.files.iter().map(|f| f.mtime_ns).max().unwrap_or(0);
        (size, mtime)
    }

    /// `v`, one of `held` volumes at `rel`; raises where a dataset could not serve it.
    fn new(root: &Path, rel: &str, v: &Volume, held: usize, seen: &Seen) -> Result<Self> {
        let at = root.join(rel);
        if v.plan(&at, &[], None, true)?.affine.is_none() {
            return Err(Error::Value(format!(
                "{}: volume {:?} has no position, orientation, pixel spacing or, for one slice, \
                 slice thickness, so its voxels have no place",
                at.display(),
                v.name
            )));
        }
        let files = v.files.iter().map(|h| {
            let name = h.path().file_name().unwrap_or_default().to_string_lossy();
            let file = if at.is_dir() {
                [rel, &name]
                    .iter()
                    .filter(|s| !s.is_empty())
                    .copied()
                    .collect::<Vec<_>>()
                    .join("/")
            } else {
                rel.to_owned()
            };
            seen.get(file.as_str())
                .map_or_else(|| stat(root, &file), |f| Ok((*f).clone()))
        });
        Ok(Unit {
            id: if held > 1 {
                format!("{rel}#{}", v.name)
            } else {
                rel.to_owned()
            },
            volume: v.name.clone(),
            n_slices: v.n_slices() as u64,
            field_strength: v.field_strength(),
            files: files.collect::<Result<_>>()?,
        })
    }
}

/// The files the walk measured, by path.
type Seen<'a> = HashMap<&'a str, &'a Found>;

/// The volume a listed row names: `volume` of the folder or file `rel`, or its only one.
pub fn unit(root: &Path, rel: &str, volume: Option<&str>) -> Result<Unit> {
    let src = Source::file(root.join(rel));
    let v = one(&src, volume)?;
    Unit::new(root, rel, &v, list(&src)?.len(), &Seen::new())
}

/// What the folder names above a series say, and what is left of the path.
struct Place<'a> {
    levels: Vec<(Level, &'a str)>,
    rest: Vec<&'a str>,
}

impl<'a> Place<'a> {
    fn of(dir: &'a str, folders: &[Level]) -> Result<Self> {
        let names: Vec<&str> = dir.split('/').filter(|d| !d.is_empty()).collect();
        if names.len() < folders.len() {
            return Err(Error::Value(format!(
                "{dir:?} holds DICOM files above the {} folder levels the profile names",
                folders.len()
            )));
        }
        let (above, rest) = names.split_at(folders.len());
        let levels: Vec<_> = folders.iter().copied().zip(above.iter().copied()).collect();
        for (level, name) in &levels {
            let is_side = side::NAMES.get(name).is_some();
            match level {
                Level::Split => {
                    side::NAMES.parse(name)?;
                }
                Level::Subject if is_side && !folders.contains(&Level::Split) => {
                    return Err(Error::Value(format!(
                        "{dir:?}: the subject folder is called {name:?}, a side of a split; use a \
                         profile whose first folder level is the split"
                    )));
                }
                _ => {}
            }
        }
        Ok(Place {
            levels,
            rest: rest.to_vec(),
        })
    }

    fn get(&self, level: Level) -> Option<String> {
        let hit = self.levels.iter().find(|(l, _)| *l == level);
        hit.map(|(_, n)| (*n).to_owned())
    }

    fn contrast(&self, volume: &str, held: usize) -> String {
        let mut parts = self.rest.clone();
        if held > 1 {
            parts.push(volume);
        }
        if parts.is_empty() {
            return "image".to_owned();
        }
        parts.join("_")
    }
}

/// The records of folder `dir`; the refused volumes go to `refused`.
fn folder(
    root: &Path,
    dir: &str,
    folders: &[Level],
    seen: &Seen,
    refused: &mut Vec<String>,
) -> Result<Vec<Record>> {
    let volumes = match all(&root.join(dir)) {
        Ok(v) => v,
        Err(e @ (Error::Io(_) | Error::Memory(_))) => return Err(e),
        Err(e) => {
            refused.push(e.to_string());
            return Ok(Vec::new());
        }
    };
    if volumes.is_empty() {
        return Ok(Vec::new());
    }
    let place = Place::of(dir, folders)?;
    let mut out = Vec::with_capacity(volumes.len());
    for v in &volumes {
        let u = match Unit::new(root, dir, v, volumes.len(), seen) {
            Ok(u) => u,
            Err(e @ (Error::Io(_) | Error::Memory(_))) => return Err(e),
            Err(e) => {
                refused.push(e.to_string());
                continue;
            }
        };
        let (size, mtime_ns) = u.measured();
        let at = Found {
            rel: dir.to_owned(),
            size,
            mtime_ns,
        };
        let subject = place.get(Level::Subject).unwrap_or_default();
        let contrast = place.contrast(&u.volume, volumes.len());
        out.push(Record {
            id: u.id,
            volume: Some(u.volume),
            session: place.get(Level::Session),
            site: place.get(Level::Site),
            split_hint: place.get(Level::Split),
            n_slices: Some(u.n_slices),
            field_strength: u.field_strength,
            ..base(&at, &subject, &contrast)
        });
    }
    Ok(out)
}

/// A subject whose folders lie under two sides would be trained on and tested on.
fn check_sides(records: &[Record]) -> Result<()> {
    let mut sides: HashMap<&str, &str> = HashMap::new();
    for r in records {
        let Some(s) = r.split_hint.as_deref() else {
            continue;
        };
        if let Some(other) = sides.insert(&r.subject_id, s)
            && other != s
        {
            return Err(Error::Value(format!(
                "subject {:?} has folders under both {other:?} and {s:?}; a subject lands on one side",
                r.subject_id
            )));
        }
    }
    Ok(())
}

pub fn records(root: &Path, files: &[Found], folders: &[Level]) -> Result<Vec<Record>> {
    let dirs: BTreeSet<&str> = files.iter().map(Found::dir).collect();
    let seen: Seen = files.iter().map(|f| (f.rel.as_str(), f)).collect();
    let (mut out, mut refused) = (Vec::new(), Vec::new());
    for dir in dirs {
        out.extend(folder(root, dir, folders, &seen, &mut refused)?);
    }
    if !refused.is_empty() {
        let more = refused.len().saturating_sub(SHOWN);
        let tail = if more > 0 {
            format!("\n  and {more} more")
        } else {
            String::new()
        };
        refused.truncate(SHOWN);
        return Err(Error::Value(format!(
            "{}: volumes no dataset can serve; name their folders in exclude_dirs to leave them \
             out:\n  {}{tail}",
            root.display(),
            refused.join("\n  ")
        )));
    }
    check_sides(&out)?;
    Ok(out)
}
