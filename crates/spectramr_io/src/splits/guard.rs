//! The subject-disjointness guard of a loader build (SPEC-LIFECYCLE-001 I10): normalise every
//! record's identity, refuse two splits that share one, and stamp each split with its digest.
//!
//! Rules of `split_guard.assert_disjoint_subjects`, with the identity read by `identity::resolve`
//! (the M4Raw rung included, under the dataset's `Naming`), which also strips and casefolds it. A declared
//! `synthetic_seed` is its own identity, `synthetic-<seed>`, and is not normalised. Order of
//! refusals: identity of every split, then `file_id` of every split, then each pair of splits
//! (identity, then exact file). Each message is the owner's, so callers can match on it.

use super::super::core::error::Error;
use super::super::core::fxhash::FxMap;
use super::super::core::pyrepr::py_str;
use super::digest::records_digest;
use super::file_id::first_missing;
use super::identity::resolve;
use super::naming::Naming;
use super::record::Rec;

/// Weakest last: a split is stamped with the weakest source any of its identities used. The one
/// table of source names and ranks (`m4raw_name` is the crate's, the other four the owner's).
pub const SOURCE_RANK: [(&str, u8); 5] = [
    ("synthetic", 0),
    ("subject_field", 1),
    ("subject_label", 2),
    ("m4raw_name", 3),
    ("file", 4),
];
const MAX_LISTED: usize = 20;

fn rank(label: &str) -> u8 {
    SOURCE_RANK
        .iter()
        .find(|r| r.0 == label)
        .map_or(u8::MAX, |r| r.1)
}

/// Why a guard refused: the three classes the Python owners raise, all `ValueError`s.
#[derive(Debug)]
pub enum GuardError {
    Leak(String),
    Identity(String),
    MissingFileId(String),
    Other(Error),
}

/// What one split held when the loader was built.
#[derive(Debug, PartialEq, Eq)]
pub struct Stamp {
    pub records_sha256: String,
    pub n_records: usize,
    pub n_identities: usize,
    pub identity_source: &'static str,
}

struct Resolved {
    identities: FxMap<String, &'static str>,
    files: FxMap<String, &'static str>,
    weakest: &'static str,
}

fn identity(
    split: &str,
    pos: usize,
    r: &Rec,
    naming: Naming,
) -> Result<(String, &'static str), GuardError> {
    if let Some(seed) = &r.seed {
        return Ok((format!("synthetic-{seed}"), "synthetic"));
    }
    if r.bare.as_deref() == Some("") {
        return Ok((String::new(), "file"));
    }
    let f = r.fields();
    if f.subject().is_none() && f.file().is_none() {
        return Err(GuardError::Identity(format!(
            "split {} record {pos} carries no subject (subject_id, patient_id, subject), no file \
             (relative_path, primary_path, file_id, path, file, input) and no synthetic_seed, so \
             it cannot be checked for leakage: {}",
            py_str(split),
            r.no_identity.as_deref().unwrap_or("")
        )));
    }
    match resolve(&f, naming) {
        Ok((key, source)) => Ok((key.into_owned(), source.as_str())),
        Err(Error::Value(m)) => Err(GuardError::Identity(format!(
            "split {} record {pos}: {m}",
            py_str(split)
        ))),
        Err(e) => Err(GuardError::Other(e)),
    }
}

fn resolve_split(split: &str, recs: &[Rec], naming: Naming) -> Result<Resolved, GuardError> {
    let mut out = Resolved {
        identities: FxMap::default(),
        files: FxMap::default(),
        weakest: "file",
    };
    for (pos, r) in recs.iter().enumerate() {
        let (key, source) = identity(split, pos, r, naming)?;
        out.identities.entry(key).or_insert(source);
        if let Some(file) = r.file_key() {
            out.files.insert(file.to_owned(), "file");
        }
    }
    let mut seen: Vec<&'static str> = out.identities.values().copied().collect();
    seen.sort_unstable_by_key(|s| rank(s));
    out.weakest = seen.last().copied().unwrap_or("file");
    Ok(out)
}

fn refuse_overlap(
    (a, ids_a): (&str, &FxMap<String, &'static str>),
    (b, ids_b): (&str, &FxMap<String, &'static str>),
) -> Result<(), GuardError> {
    let mut shared: Vec<&String> = ids_a.keys().filter(|k| ids_b.contains_key(*k)).collect();
    if shared.is_empty() {
        return Ok(());
    }
    shared.sort_unstable();
    let mut kinds: Vec<&str> = shared.iter().flat_map(|k| [ids_a[*k], ids_b[*k]]).collect();
    kinds.sort_unstable();
    kinds.dedup();
    let listed: Vec<String> = shared.iter().take(MAX_LISTED).map(|k| py_str(k)).collect();
    Err(GuardError::Leak(format!(
        "the {} and {} splits share {} identities (key: {}); first {}: [{}]. Rebuild the split \
         (its manifests, or the dataset's own split) so each subject sits in one split.",
        py_str(a),
        py_str(b),
        shared.len(),
        kinds.join("/"),
        shared.len().min(MAX_LISTED),
        listed.join(", ")
    )))
}

/// `assert_disjoint_subjects`: `splits` in the order the caller names them.
pub fn guard(
    splits: &[(String, Vec<Rec>)],
    dataset: &str,
    naming: Naming,
) -> Result<Vec<(String, Stamp)>, GuardError> {
    let resolved = splits
        .iter()
        .map(|(n, recs)| resolve_split(n, recs, naming))
        .collect::<Result<Vec<_>, _>>()?;
    for (_, recs) in splits {
        if let Some(m) = first_missing(recs, dataset, "split guard (record digest)") {
            return Err(GuardError::MissingFileId(m));
        }
    }
    for (i, a) in splits.iter().enumerate() {
        for (j, b) in splits.iter().enumerate().skip(i + 1) {
            refuse_overlap(
                (&a.0, &resolved[i].identities),
                (&b.0, &resolved[j].identities),
            )?;
            refuse_overlap((&a.0, &resolved[i].files), (&b.0, &resolved[j].files))?;
        }
    }
    splits
        .iter()
        .zip(&resolved)
        .map(|((name, recs), r)| {
            let records_sha256 = records_digest(recs).map_err(GuardError::Other)?;
            let stamp = Stamp {
                records_sha256,
                n_records: recs.len(),
                n_identities: r.identities.len(),
                identity_source: r.weakest,
            };
            Ok((name.clone(), stamp))
        })
        .collect()
}
