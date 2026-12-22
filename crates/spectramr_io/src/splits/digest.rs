//! `records_digest` and `record_split_key`: the identity of a split's records, byte-for-byte.
//!
//! The digest is SHA-256 of `json.dumps(sorted([key, file name] for each record))`; the key is
//! the subject as written (not normalised), which is why copies of one manifest verify against
//! each other. Python keys a record with no identity as `record-<id()>`, a number that differs
//! per process and so verifies nothing; here such a record raises.

use super::super::core::error::{Error, Result};
use super::pytext::json_ascii;
use super::record::Rec;
use crate::core::sha256::sha256_hex;

/// `record_split_key`.
pub fn written_key(r: &Rec) -> Result<&str> {
    r.written().map(|w| w.0).ok_or_else(|| {
        Error::Value(
            "a record carries no subject and no file, so it has no deterministic split key".into(),
        )
    })
}

/// `records_digest`.
pub fn records_digest(recs: &[Rec]) -> Result<String> {
    let mut rows = Vec::with_capacity(recs.len());
    for r in recs {
        rows.push((written_key(r)?, r.digest_name()));
    }
    rows.sort_unstable();
    let mut json = String::from("[");
    for (i, (key, name)) in rows.iter().enumerate() {
        json.push_str(if i == 0 { "[" } else { ", [" });
        json_ascii(key, &mut json);
        json.push_str(", ");
        json_ascii(name, &mut json);
        json.push(']');
    }
    json.push(']');
    Ok(sha256_hex(json.as_bytes()))
}
