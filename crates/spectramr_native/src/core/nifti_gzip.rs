//! gzip inflate for the NIfTI reader through libdeflate's `_ex` API, which reports the bytes each
//! member consumed, so concatenated members (the native gzip writer's multi-thread output) are
//! read in full. `libdeflater` alone stops after the first member.

use super::nifti::{Result, fmt_err};
use libdeflate_sys as sys;

struct Inflater(*mut sys::libdeflate_decompressor);
impl Drop for Inflater {
    fn drop(&mut self) {
        // SAFETY: `self.0` came from `libdeflate_alloc_decompressor`, is non-null (checked at
        // construction) and is freed exactly once, here.
        unsafe { sys::libdeflate_free_decompressor(self.0) }
    }
}

/// Inflate concatenated gzip members until `want(prefix)` (asked until it returns a size) is
/// covered or the input ends. Zero padding after the last member is accepted, other bytes raise.
pub fn inflate(gz: &[u8], mut want: impl FnMut(&[u8]) -> Result<Option<usize>>) -> Result<Vec<u8>> {
    // SAFETY: allocation has no preconditions; a null result is checked before any use.
    let d = Inflater(unsafe { sys::libdeflate_alloc_decompressor() });
    if d.0.is_null() {
        return fmt_err("libdeflate could not allocate a decompressor");
    }
    // ISIZE of the last member: exact for a single member < 4 GiB, a first guess otherwise.
    let hint = match gz {
        [.., a, b, c, d] => u32::from_le_bytes([*a, *b, *c, *d]) as usize,
        _ => 0,
    };
    // DEFLATE expands at most 1032:1, so no stream inflates beyond this.
    let bound = gz.len().saturating_mul(1032);
    let first = hint.min(bound).max(1 << 16);
    let mut out: Vec<u8> = Vec::new();
    if out.try_reserve(first).is_err() {
        return fmt_err(format!("cannot allocate {first} bytes to inflate"));
    }
    let (mut inp, mut target) = (0usize, None::<usize>);
    while inp < gz.len() && target.is_none_or(|t| out.len() < t) {
        if gz[inp..].iter().all(|&b| b == 0) {
            break;
        }
        let (mut used, mut wrote) = (0usize, 0usize);
        let spare = out.capacity() - out.len();
        // SAFETY: libdeflate reads `gz[inp..]` and writes at most `spare` bytes of `out`'s spare
        // capacity; `wrote` of them are initialised on success.
        let r = unsafe {
            sys::libdeflate_gzip_decompress_ex(
                d.0,
                gz[inp..].as_ptr().cast(),
                gz.len() - inp,
                out.as_mut_ptr().add(out.len()).cast(),
                spare,
                &mut used,
                &mut wrote,
            )
        };
        match r {
            sys::libdeflate_result_LIBDEFLATE_SUCCESS => {
                // SAFETY: libdeflate initialised `wrote` (<= spare) bytes past the old length.
                unsafe { out.set_len(out.len() + wrote) };
                inp += used;
            }
            sys::libdeflate_result_LIBDEFLATE_INSUFFICIENT_SPACE => {
                // `reserve(n)` guarantees room for `len + n`: ask for the room already held plus a
                // doubling, or a buffer shorter than one member never grows and the loop spins.
                let short = target.map_or(0, |t| t.saturating_sub(out.len())).min(bound);
                let grow = spare + out.capacity().max(short).max(1 << 16);
                if out.try_reserve(grow).is_err() {
                    return fmt_err(format!("cannot allocate {grow} more bytes to inflate"));
                }
                continue;
            }
            _ => return fmt_err(format!("corrupt gzip member at compressed byte {inp}")),
        }
        if target.is_none() {
            target = want(&out)?;
            // The target comes from header fields: reserve it only up to what the input can
            // inflate to, so a corrupt vox_offset ends in the truncation check, not an abort.
            if let Some(t) = target {
                let _ = out.try_reserve(t.saturating_sub(out.len()).min(bound));
            }
        }
    }
    Ok(out)
}

/// ISIZE of the last gzip member: the inflated size of a single-member stream below 4 GiB.
pub fn isize_hint(gz: &[u8]) -> usize {
    let at = gz.len().saturating_sub(4);
    gz.get(at..).map_or(0, |b| {
        u32::from_le_bytes(b.try_into().unwrap_or([0; 4])) as usize
    })
}

/// Inflate every member into `out`; `Ok(None)` when they do not fit (multi-member stream or a
/// wrong ISIZE), so the caller can fall back to [`inflate`]. Returns the bytes written.
pub fn inflate_into(gz: &[u8], out: &mut [u8]) -> Result<Option<usize>> {
    // SAFETY: allocation has no preconditions; a null result is checked before any use.
    let d = Inflater(unsafe { sys::libdeflate_alloc_decompressor() });
    if d.0.is_null() {
        return fmt_err("libdeflate could not allocate a decompressor");
    }
    let (mut inp, mut pos) = (0usize, 0usize);
    while inp < gz.len() && !gz[inp..].iter().all(|&b| b == 0) {
        let (mut used, mut wrote) = (0usize, 0usize);
        // SAFETY: libdeflate reads `gz[inp..]` and writes at most `out.len() - pos` bytes.
        let r = unsafe {
            sys::libdeflate_gzip_decompress_ex(
                d.0,
                gz[inp..].as_ptr().cast(),
                gz.len() - inp,
                out[pos..].as_mut_ptr().cast(),
                out.len() - pos,
                &mut used,
                &mut wrote,
            )
        };
        match r {
            sys::libdeflate_result_LIBDEFLATE_SUCCESS => (inp, pos) = (inp + used, pos + wrote),
            sys::libdeflate_result_LIBDEFLATE_INSUFFICIENT_SPACE => return Ok(None),
            _ => return fmt_err(format!("corrupt gzip member at compressed byte {inp}")),
        }
    }
    Ok(Some(pos))
}
