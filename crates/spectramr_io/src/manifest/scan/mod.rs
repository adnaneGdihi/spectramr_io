//! The directory scanner: a tree and a profile in, a validated `Manifest` out. A tree that
//! yields no record, a half pair, a name the profile cannot parse and an unextracted archive
//! each raise; nothing is skipped to make a scan succeed.

mod cfl;
mod files;
mod h5;
mod listed;
mod nifti;
mod slices;
mod walk;

use super::super::core::error::{Error, Result};
use super::super::core::py_json::Value;
use super::defaults::{V, set};
use super::model::{Manifest, generated, records_digest};
use super::pairing;
use super::profile::{Profile, Scan};
use super::record::Record;
use super::validate::{refused_suffix, validate_rows};
pub use listed::{from_files, from_pairs};
use std::collections::HashSet;
use std::path::Path;
use walk::Found;

fn read(files: &[Found], scan: &Scan) -> Result<Vec<Record>> {
    match scan {
        Scan::H5 {
            naming,
            exclude,
            ext,
        } => h5::records(files, *naming, exclude, ext),
        Scan::Bids { dirs, exclude, ext } => nifti::bids(files, dirs, exclude, ext),
        Scan::Files { ext, exclude } => files::records(files, ext, exclude),
        Scan::NpySlices => slices::records(files),
        Scan::Cfl => cfl::records(files),
        Scan::FlatNifti(ext) => nifti::flat(files, ext),
    }
}

fn distinct<'a>(it: impl Iterator<Item = &'a str>) -> u64 {
    it.collect::<HashSet<_>>().len() as u64
}

fn check_root(root: &Path) -> Result<()> {
    let shown = root.display();
    if root.is_file() {
        let why = refused_suffix(&root.to_string_lossy()).unwrap_or("a file, not a data root");
        return Err(Error::Value(format!("{shown}: {why}")));
    }
    if !root.is_dir() {
        return Err(Error::Value(format!("data root {shown} does not exist")));
    }
    Ok(())
}

/// The manifest of `records`: counts into `dataset`, the data root, the digests of `files` and of
/// the table, and the rules every manifest meets. The one owner of this tail for the scanner and
/// the list builders.
fn assemble(
    root: &Path,
    profile: &Profile,
    mut dataset: Value,
    records: Vec<Record>,
    files: &[Found],
    created_utc: &str,
    relocatable: bool,
) -> Result<Manifest> {
    set(&mut dataset, "counts.records", &V::U(records.len() as u64))?;
    set(
        &mut dataset,
        "counts.subjects",
        &V::U(distinct(records.iter().map(|r| r.subject_id.as_str()))),
    )?;
    let sessions = distinct(records.iter().filter_map(|r| r.session.as_deref()));
    if sessions > 0 {
        set(&mut dataset, "counts.sessions", &V::U(sessions))?;
    }
    let data_root = if relocatable {
        String::new()
    } else {
        std::fs::canonicalize(root)?.to_string_lossy().into_owned()
    };
    let m = Manifest {
        dataset,
        layout: profile.layout()?,
        data_root,
        generated: generated(
            created_utc,
            &walk::tree_digest(files),
            &records_digest(&records)?,
        ),
        records,
    };
    validate_rows(&m)?;
    Ok(m)
}

/// Scans `root` as `profile` describes. `relocatable` writes `data_root: ""`.
pub fn build(
    root: &Path,
    profile: &Profile,
    created_utc: &str,
    relocatable: bool,
) -> Result<Manifest> {
    check_root(root)?;
    let shown = root.display();
    let files = walk::list(root)?;
    let mut records = read(&files, &profile.scan)?;
    if records.is_empty() {
        let zip = files.iter().find(|f| refused_suffix(f.name()).is_some());
        return Err(Error::Value(match zip {
            Some(z) => format!(
                "{shown}: no records for profile {}, and {} is refused ({}); extract it first",
                profile.key,
                z.rel,
                refused_suffix(z.name()).unwrap_or_default()
            ),
            None => format!("{shown}: no records for profile {}", profile.key),
        }));
    }
    let dataset = profile.dataset()?;
    pairing::apply(&mut records, &dataset)?;
    assemble(
        root,
        profile,
        dataset,
        records,
        &files,
        created_utc,
        relocatable,
    )
}
