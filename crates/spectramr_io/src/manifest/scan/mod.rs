//! The directory scanner: a tree and a profile in, a validated `Manifest` out. A tree that
//! yields no record, a half pair, a name the profile cannot parse and an unextracted archive
//! each raise; nothing is skipped to make a scan succeed.

mod cfl;
mod dicom;
mod files;
mod h5;
mod listed;
mod measure;
mod nifti;
mod slices;
mod walk;

use super::super::core::error::{Error, Result};
use super::super::core::py_json::Value;
use super::defaults::{V, set};
use super::model::{Builder, Manifest, generated, records_digest};
use super::pairing;
use super::profile::Profile;
use super::record::Record;
use super::scan_kind::{Scan, ScanKind};
use super::validate::{check_path, refused_suffix, validate_rows};
pub use listed::{from_files, from_files_filtered, from_pairs};
use std::collections::HashSet;
use std::path::Path;
use walk::{Ext, Found, Tree};

impl Scan {
    /// The extensions this scan matches and whether it folds case: the one place either is
    /// decided, read by the scan and by `from_files`.
    pub fn ext(&self) -> Ext<'_> {
        Ext {
            set: &self.ext,
            fold: matches!(self.kind, ScanKind::Files),
        }
    }
}

fn read(root: &Path, files: &[Found], scan: &Scan) -> Result<Vec<Record>> {
    let ext = scan.ext();
    match &scan.kind {
        ScanKind::H5 { naming } => h5::records(files, *naming, ext),
        ScanKind::Bids { dirs } => nifti::bids(files, dirs, ext),
        ScanKind::Dicom { folders } => dicom::records(root, files, folders),
        ScanKind::Files => files::records(files, ext),
        ScanKind::NpySlices => slices::records(files, ext),
        ScanKind::Cfl => cfl::records(files, ext),
        ScanKind::FlatNifti => nifti::flat(files, ext),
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
/// the table, the directories the walk left out, and the rules every manifest meets.
/// The one owner of this tail for the scanner and the list builders.
fn assemble(
    root: &Path,
    profile: &Profile,
    mut dataset: Value,
    records: Vec<Record>,
    tree: Tree,
    (builder, created_utc): (Builder, &str),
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
            builder,
            (&walk::tree_digest(tree.files), &records_digest(&records)?),
            tree.exclude,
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
    build_without(root, profile, &[], (created_utc, relocatable))
}

/// `build` leaving out `also`, root-relative directories, besides those the profile excludes; each
/// must exist, and all are stamped into the manifest.
pub fn build_without(
    root: &Path,
    profile: &Profile,
    also: &[String],
    (created_utc, relocatable): (&str, bool),
) -> Result<Manifest> {
    check_root(root)?;
    let shown = root.display();
    for d in also {
        check_path(d, "exclude_dirs")?;
    }
    let exclude = &[&profile.scan.exclude[..], also].concat()[..];
    let (files, hit) = walk::list(root, exclude)?;
    let mut records = read(root, &files, &profile.scan)?;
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
    walk::refuse_unmatched(root, exclude, &hit)?;
    let dataset = profile.dataset()?;
    pairing::apply(&mut records, &dataset)?;
    assemble(
        root,
        profile,
        dataset,
        records,
        Tree {
            files: &files,
            exclude,
        },
        (Builder::Scan, created_utc),
        relocatable,
    )
}
