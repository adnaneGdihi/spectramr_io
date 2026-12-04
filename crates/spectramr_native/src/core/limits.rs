//! Bounds a file's own length puts on what it may make the reader allocate.

use super::error::{Error, Result};
use std::alloc::{Layout, alloc_zeroed};

/// DEFLATE expands at most 1032:1, so `packed` compressed bytes cannot inflate past this.
pub fn inflate_bound(packed: u64) -> u64 {
    packed.saturating_mul(1032)
}

/// `n` zero bytes for `what`, or an error when the allocator refuses (never an abort). The pages
/// come zeroed from the allocator and are committed only when written, so a size a file merely
/// declares costs nothing until data fills it.
pub fn try_zeroed(n: usize, what: &str) -> Result<Vec<u8>> {
    if n == 0 {
        return Ok(Vec::new());
    }
    let refused = || Error::Value(format!("cannot allocate {n} bytes for {what}"));
    let layout = Layout::array::<u8>(n).map_err(|_| refused())?;
    // SAFETY: `layout` has a non-zero size.
    let p = unsafe { alloc_zeroed(layout) };
    if p.is_null() {
        return Err(refused());
    }
    // SAFETY: `p` is a live global-allocator block of `n` bytes with `u8`'s layout, all
    // initialised to zero, and nothing else owns it.
    Ok(unsafe { Vec::from_raw_parts(p, n, n) })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_refused_size_is_an_error_and_a_granted_one_is_zero() {
        assert!(try_zeroed(usize::MAX, "a test").is_err());
        assert!(try_zeroed(0, "a test").unwrap().is_empty());
        let v = try_zeroed(4096, "a test").unwrap();
        assert!(v.len() == 4096 && v.iter().all(|&b| b == 0));
        assert_eq!(inflate_bound(u64::MAX), u64::MAX);
    }
}
