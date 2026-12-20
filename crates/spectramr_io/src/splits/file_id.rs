//! `require_file_ids`: a per-volume consumer never replaces a missing `file_id` (ruling 2026-11-29).

use super::super::core::pyrepr::py_str;
use super::record::Rec;

/// The refusal for a record without `file_id`; `described` names the record.
pub fn missing_message(dataset: &str, wher: &str, described: &str) -> String {
    format!(
        "dataset {}: a volume has no file_id, which the {wher} needs to tell volumes apart; \
         offending record: {described}. Make the dataset stamp 'file_id' on every record \
         (manifests carry it; a custom index must add it).",
        py_str(dataset)
    )
}

/// The first record without a `file_id`, as the refusal that names it.
pub fn first_missing(recs: &[Rec], dataset: &str, wher: &str) -> Option<String> {
    recs.iter()
        .find_map(|r| r.no_file_id.as_deref())
        .map(|d| missing_message(dataset, wher, d))
}

/// `require_file_ids`: every record's `file_id` as text, or the refusal for the first without one.
pub fn file_ids(recs: &[Rec], dataset: &str, wher: &str) -> Result<Vec<String>, String> {
    if let Some(m) = first_missing(recs, dataset, wher) {
        return Err(m);
    }
    Ok(recs.iter().filter_map(|r| r.file_id.clone()).collect())
}
