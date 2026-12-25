//! The one owner of the calls that differ between operating systems: positional reads, read-ahead
//! hints, file locks and identity, read-only mappings, fork handlers, the fd limit, host name,
//! random bytes, memory size and thread affinity. `unix` serves Linux and macOS, `windows` the rest.
//! Only Linux has run its tests; see the README's platform table.

#[cfg_attr(unix, path = "unix.rs")]
#[cfg_attr(windows, path = "windows.rs")]
mod imp;

#[cfg_attr(target_os = "linux", path = "affinity_linux.rs")]
#[cfg_attr(not(target_os = "linux"), path = "affinity_none.rs")]
mod affinity;

pub use affinity::CpuSet;
pub use imp::*;

use std::fs::File;
use std::io;

/// Blocks until this process holds the exclusive lock on `f`; it is released when `f` closes.
pub fn lock_exclusive(f: &File) -> io::Result<()> {
    loop {
        match f.lock() {
            Err(e) if e.kind() == io::ErrorKind::Interrupted => {}
            r => return r,
        }
    }
}
