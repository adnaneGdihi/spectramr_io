//! The directory scanner: a tree and a profile in, a validated `Manifest` out. A tree that
//! yields no record, a half pair, a name the profile cannot parse and an unextracted archive
//! each raise; nothing is skipped to make a scan succeed.

mod cfl;
mod h5;
mod nifti;
mod slices;
pub mod walk;

use super::super::core::error::{Error, Result};
use super::defaults::{V, set};
use super::model::{Generated, Manifest};
use super::profile::{Profile, Scan};
use super::record::Record;
use super::validate::validate;
use super::write::records_text;
use std::collections::HashSet;
use std::path::Path;
use walk::Found;

fn read(files: &[Found], scan: Scan) -> Result<Vec<Record>> {
    match scan {
        Scan::H5(n) => h5::records(files, n),
        Scan::Bids => nifti::bids(files),
        Scan::NpySlices => slices::records(files),
        Scan::Cfl => cfl::records(files),
        Scan::FlatNifti => nifti::flat(files),
    }
}

fn distinct<'a>(it: impl Iterator<Item = &'a str>) -> u64 {
    it.collect::<HashSet<_>>().len() as u64
}

/// Scans `root` as `profile` describes. `relocatable` writes `data_root: ""`.
pub fn build(
    root: &Path,
    profile: &Profile,
    created_utc: &str,
    relocatable: bool,
) -> Result<Manifest> {
    let shown = root.display();
    if root.is_file() {
        let zip = root
            .extension()
            .is_some_and(|e| e.eq_ignore_ascii_case("zip"));
        let what = if zip {
            "an unextracted zip; extract it and scan the directory"
        } else {
            "a file, not a data root"
        };
        return Err(Error::Value(format!("{shown}: {what}")));
    }
    if !root.is_dir() {
        return Err(Error::Value(format!("data root {shown} does not exist")));
    }
    let files = walk::list(root)?;
    let records = read(&files, profile.scan)?;
    if records.is_empty() {
        let zip = files
            .iter()
            .find(|f| f.name().to_ascii_lowercase().ends_with(".zip"));
        return Err(Error::Value(match zip {
            Some(z) => format!(
                "{shown}: no records for profile {}, and {} is an unextracted zip; extract it first",
                profile.key, z.rel
            ),
            None => format!("{shown}: no records for profile {}", profile.key),
        }));
    }
    let mut dataset = profile.dataset()?;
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
        generated: Generated {
            crate_version: env!("CARGO_PKG_VERSION").to_owned(),
            created_utc: created_utc.to_owned(),
            tree_sha256: walk::tree_digest(&files),
            records_sha256: super::digest::sha256_hex(&[records_text(&records)?.as_bytes()]),
        },
        records,
    };
    validate(&m)?;
    Ok(m)
}
