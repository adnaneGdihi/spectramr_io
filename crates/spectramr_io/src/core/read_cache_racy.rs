//! When the reader cache may trust a file's identity. `FileId` (dev, ino, size, mtime, ctime) tells
//! two versions of a file apart only when the change landed in a later timestamp tick: the kernel
//! stamps ctime from a coarse clock (one jiffy, 1 ms at HZ=1000), so a same-size rewrite in place
//! within the tick of the read, its mtime put back, leaves every field equal (measured: 148 of
//! 200 such rewrites on tmpfs served the stale block before this check).
//!
//! The rule is git's racy-clean rule, and [`is_racy`] is its one owner (re-exported by
//! `read_cache`, with [`RACY_NS`]): an entry read while its file's ctime was within
//! [`RACY_NS`] of now is *racy*. A racy block keeps a fingerprint of the source bytes it was
//! decoded from and is re-fingerprinted on every hit; a racy item is not kept at all. Once a file
//! is older than the window when it is read, any later change gets a later ctime, so the identity
//! alone is exact. The window covers the local tick and a coarse server clock (NFS servers on
//! one-second filesystems); a server clock running more than the window behind this host is not
//! covered.

use super::error::Result;
use super::read_cache_store::FileId;
use std::fs::File;
use std::os::fd::{FromRawFd, RawFd};
use std::os::unix::fs::FileExt;

/// How recent a file's last change may be for its identity to be ambiguous.
pub const RACY_NS: i128 = 2_000_000_000;

/// The source-byte fingerprint of a racy block, when it has one.
pub type Fingerprint<'a> = &'a dyn Fn() -> Result<u64>;

fn now_ns() -> i128 {
    match std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH) {
        Ok(d) => d.as_nanos() as i128,
        Err(_) => 0,
    }
}

/// Whether a read of the file `id` now could miss a change made in the same tick.
pub fn is_racy(id: &FileId) -> bool {
    id.ctime_ns.max(id.mtime_ns) + RACY_NS > now_ns()
}

/// blake2b-64 of `len` bytes of `file` at `at` (the compressed bytes a block is decoded from).
pub fn fingerprint(file: &File, at: u64, len: u64) -> Result<u64> {
    let mut state = blake2b_simd::Params::new().hash_length(8).to_state();
    let mut buf = vec![0u8; (len as usize).min(1 << 20)];
    let (mut off, end) = (at, at.saturating_add(len));
    while off < end {
        let n = buf.len().min((end - off) as usize);
        let got = file.read_at(&mut buf[..n], off)?;
        if got == 0 {
            break;
        }
        state.update(&buf[..got]);
        off += got as u64;
    }
    state.update(&off.to_le_bytes());
    let mut w = [0u8; 8];
    w.copy_from_slice(state.finalize().as_bytes());
    Ok(u64::from_le_bytes(w))
}

/// [`fingerprint`] through a borrowed descriptor, for a caller whose `File` is mutably borrowed
/// by the decode it races with.
pub fn fingerprint_fd(fd: RawFd, at: u64, len: u64) -> Result<u64> {
    // SAFETY: the caller's `File` owns `fd` and outlives this call; `ManuallyDrop` never closes it.
    let f = std::mem::ManuallyDrop::new(unsafe { File::from_raw_fd(fd) });
    fingerprint(&f, at, len)
}
