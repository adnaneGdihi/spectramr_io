//! `load_index`: a manifest file or a data directory in, the split of its records and the
//! provenance that reproduces it out. Both sources reach the one record table, so a split of a
//! scanned tree and a split of its manifest agree.

use super::super::core::error::{Error, Result};
use super::super::core::py_json::Value;
use super::super::splits::echo;
use super::super::splits::identity::{Columns, KEY_NAMES};
use super::super::splits::strategy::{Post, SplitStrategy, split};
use super::clock::now_utc;
use super::model::Manifest;
use super::profile::{keys, profile_for};
use super::record::{Cellref, FIELDS, Record, SPLIT_COLUMNS};
use super::scan::build;
use super::source::{self, refuse_kind};
use std::path::{Path, PathBuf};

/// What the caller supplied or chose; everything else the manifest says about itself.
#[derive(Debug)]
pub struct Provenance {
    pub source_path: String,
    /// The digest of the manifest file; absent for a scanned directory, which has no file.
    pub manifest_digest: Option<String>,
    pub seed: u64,
    /// The resolved strategy and select, defaults visible.
    pub strategy: Value,
    pub select: Value,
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

/// The split columns of `records` that `wanted` marks, from the `SPLIT_COLUMNS` table.
fn record_columns<'a>(
    records: &'a [Record],
    wanted: &[bool; KEY_NAMES.len()],
) -> Result<Columns<'a>> {
    let mut picked: Vec<(usize, usize, Vec<Option<&'a str>>)> = Vec::new();
    for (slot, key) in KEY_NAMES.iter().enumerate() {
        let Some((_, field)) = SPLIT_COLUMNS.iter().find(|(k, _)| k == key) else {
            return Err(Error::Value(format!(
                "SPLIT_COLUMNS lacks the split key {key:?}"
            )));
        };
        if let (true, Some(f)) = (wanted[slot], field) {
            let at = FIELDS
                .iter()
                .position(|n| n == f)
                .expect("SPLIT_COLUMNS names a record column");
            picked.push((slot, at, Vec::with_capacity(records.len())));
        }
    }
    for r in records {
        let cells = r.cells();
        for (_, at, col) in &mut picked {
            col.push(match cells[*at] {
                Cellref::Str(s) => Some(s),
                _ => None,
            });
        }
    }
    let mut by_key: Vec<Option<Vec<Option<&'a str>>>> =
        (0..KEY_NAMES.len()).map(|_| None).collect();
    picked
        .into_iter()
        .for_each(|(slot, _, col)| by_key[slot] = Some(col));
    Columns::from_source(records.len(), wanted, |key| {
        let slot = KEY_NAMES.iter().position(|n| *n == key)?;
        by_key[slot].take()
    })
}

pub fn load_index(
    source: &Path,
    profile_key: Option<&str>,
    strategy: &SplitStrategy<'_>,
    seed: u64,
    post: &Post,
) -> Result<Indexed> {
    let (manifest, root, digest) = if source.is_dir() {
        let key = profile_key.ok_or_else(|| {
            Error::Value(format!(
                "{}: a directory needs a profile to be scanned; pass `profile=` (one of [{}])",
                source.display(),
                keys().join(", ")
            ))
        })?;
        (
            build(source, profile_for(key)?, &now_utc(), false)?,
            source.to_path_buf(),
            None,
        )
    } else if profile_key.is_some() {
        return Err(Error::Value(format!(
            "{}: `profile=` applies to a directory; a manifest carries its own dataset block",
            source.display()
        )));
    } else {
        refuse_kind(source)?;
        let r = source::read(source)?;
        (r.manifest, r.root, Some(r.digest))
    };
    let wanted = strategy.reads(post.needs_identity());
    let (train, val, test, few_shot) = {
        let cols = record_columns(&manifest.records, &wanted)?;
        let out = split(&cols, strategy, seed, post)?;
        (
            out.part.train,
            out.part.val,
            out.part.test,
            out.few_shot.into_iter().map(String::from).collect(),
        )
    };
    let provenance = Provenance {
        source_path: source.display().to_string(),
        manifest_digest: digest,
        seed,
        strategy: echo::strategy(strategy),
        select: echo::post(post),
    };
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
