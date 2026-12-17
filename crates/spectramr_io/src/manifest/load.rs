//! `load_index`: a manifest file or a data directory in, the split of its records and the
//! provenance that reproduces it out. Both sources reach the one record table, so a split of a
//! scanned tree and a split of its manifest agree.

use super::super::core::error::{Error, Result};
use super::super::splits::identity::{Columns, KEY_NAMES};
use super::super::splits::strategy::{Post, SplitStrategy, split};
use super::clock::now_utc;
use super::model::{Manifest, VERSION, records_digest};
use super::profile::profile;
use super::scan::build;
use super::source::{self, refuse_kind};
use std::path::{Path, PathBuf};

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Provenance {
    /// `manifest` or `directory`.
    pub source: &'static str,
    pub source_path: String,
    /// sha256 of the manifest file; absent for a scanned directory, which has no file.
    pub manifest_sha256: Option<String>,
    pub tree_sha256: String,
    /// sha256 of the record table before the split.
    pub records_digest: String,
    pub n_records: usize,
    pub manifest_version: &'static str,
    pub crate_version: &'static str,
    pub dataset_kind: String,
    pub seed: u64,
}

#[derive(Debug)]
pub struct Indexed {
    pub manifest: Manifest,
    pub root: PathBuf,
    pub train: Vec<usize>,
    pub val: Vec<usize>,
    pub test: Vec<usize>,
    pub few_shot: Vec<String>,
    pub provenance: Provenance,
}

fn kind_of(m: &Manifest) -> String {
    use super::super::core::py_json::Value;
    match &m.dataset {
        Value::Obj(d) => d
            .iter()
            .find(|(k, _)| k == "kind")
            .and_then(|(_, v)| match v {
                Value::Str(s) => Some(s.clone()),
                _ => None,
            }),
        _ => None,
    }
    .unwrap_or_default()
}

/// The record columns the split reads, by crate column name.
fn column<'a>(m: &'a Manifest, key: &str) -> Option<Vec<Option<&'a str>>> {
    let get: fn(&super::record::Record) -> Option<&str> = match key {
        "subject_id" => |r| Some(&r.subject_id),
        "path" => |r| Some(&r.path),
        "site" => |r| r.site.as_deref(),
        "input_contrast" => |r| Some(&r.contrast),
        "target_contrast" => |r| r.target_contrast.as_deref(),
        "split_hint" => |r| r.split_hint.as_deref(),
        _ => return None,
    };
    Some(m.records.iter().map(get).collect())
}

pub fn load_index(
    source: &Path,
    profile_key: Option<&str>,
    strategy: &SplitStrategy<'_>,
    seed: u64,
    post: &Post,
) -> Result<Indexed> {
    refuse_kind_dir(source)?;
    let (manifest, root, sha, kind) = if source.is_dir() {
        let key = profile_key.ok_or_else(|| {
            Error::Value(format!(
                "{}: a directory needs a profile to be scanned; pass `profile=` (one of [{}])",
                source.display(),
                super::profile::keys().join(", ")
            ))
        })?;
        let m = build(source, profile(key)?, &now_utc(), false)?;
        (m, source.to_path_buf(), None, "directory")
    } else if profile_key.is_some() {
        return Err(Error::Value(format!(
            "{}: `profile=` applies to a directory; a manifest carries its own dataset block",
            source.display()
        )));
    } else {
        let r = source::read(source)?;
        (r.manifest, r.root, Some(r.sha256), "manifest")
    };
    let digest = records_digest(&manifest.records)?;
    let wanted = strategy.reads(post.needs_identity());
    let mut cols = Columns::default();
    for (slot, key) in KEY_NAMES.iter().enumerate() {
        match column(&manifest, key).filter(|_| wanted[slot]) {
            Some(c) => cols.set(key, c)?,
            None => cols.set_len(key, manifest.records.len())?,
        }
    }
    let out = split(&cols, strategy, seed, post)?;
    let few_shot = out.few_shot.into_iter().map(String::from).collect();
    let provenance = Provenance {
        source: kind,
        source_path: source.display().to_string(),
        manifest_sha256: sha,
        tree_sha256: manifest.generated.tree_sha256.clone(),
        records_digest: digest,
        n_records: manifest.records.len(),
        manifest_version: VERSION,
        crate_version: env!("CARGO_PKG_VERSION"),
        dataset_kind: kind_of(&manifest),
        seed,
    };
    let (train, val, test) = (out.part.train, out.part.val, out.part.test);
    Ok(Indexed {
        manifest,
        root,
        train,
        val,
        test,
        few_shot,
        provenance,
    })
}

/// A directory has no file name to refuse; anything else goes through the file-kind check.
fn refuse_kind_dir(source: &Path) -> Result<()> {
    if source.is_dir() {
        Ok(())
    } else {
        refuse_kind(source)
    }
}
