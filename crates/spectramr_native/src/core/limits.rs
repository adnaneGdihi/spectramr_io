//! Bounds a file's own length puts on what it may make the reader allocate.

use super::error::{Error, Result};

/// DEFLATE expands at most 1032:1, so `packed` compressed bytes cannot inflate past this.
pub fn inflate_bound(packed: u64) -> u64 {
    packed.saturating_mul(1032)
}

/// `n` zero bytes for `what`, or an error when the allocator refuses (never an abort).
pub fn try_zeroed(n: usize, what: &str) -> Result<Vec<u8>> {
    let mut v = Vec::new();
    v.try_reserve_exact(n)
        .map_err(|_| Error::Value(format!("cannot allocate {n} bytes for {what}")))?;
    v.resize(n, 0);
    Ok(v)
}
