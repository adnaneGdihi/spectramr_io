//! Linux and macOS.

use super::super::read_cache_store::FileId;
use std::fs::{File, Metadata, OpenOptions};
use std::io::{self, ErrorKind};
use std::mem::{ManuallyDrop, MaybeUninit};
use std::os::fd::{AsRawFd, FromRawFd, RawFd};
use std::os::unix::fs::{MetadataExt, OpenOptionsExt};
use std::path::Path;

pub use std::os::unix::fs::FileExt;

/// One `pread` into memory that may be uninitialised; the kernel writes it and never reads it.
pub fn pread(file: &File, out: &mut [MaybeUninit<u8>], offset: u64) -> io::Result<usize> {
    let off = libc::off_t::try_from(offset)
        .map_err(|_| io::Error::new(ErrorKind::InvalidInput, "file offset exceeds i64"))?;
    // SAFETY: `out` is `out.len()` bytes of memory the caller owns for the call; the kernel writes
    // at most that many bytes into it and nothing else is touched.
    let n = unsafe { libc::pread(file.as_raw_fd(), out.as_mut_ptr().cast(), out.len(), off) };
    usize::try_from(n).map_err(|_| io::Error::last_os_error())
}

/// Whether [`advise_willneed`] reaches the kernel.
pub const HAS_WILLNEED: bool = true;

/// Asks the kernel to start reading `len` bytes at `off`; the caller has checked they fit `off_t`.
#[cfg(not(target_os = "macos"))]
pub fn advise_willneed(f: &File, off: u64, len: u64) -> io::Result<()> {
    // SAFETY: a plain syscall on an open descriptor; it reads no memory of ours.
    let rc = unsafe {
        libc::posix_fadvise(
            f.as_raw_fd(),
            off as libc::off_t,
            len as libc::off_t,
            libc::POSIX_FADV_WILLNEED,
        )
    };
    match rc {
        0 => Ok(()),
        e => Err(io::Error::from_raw_os_error(e)),
    }
}

/// macOS has no `posix_fadvise`; `F_RDADVISE` is its read-ahead hint.
#[cfg(target_os = "macos")]
pub fn advise_willneed(f: &File, off: u64, len: u64) -> io::Result<()> {
    let ra = libc::radvisory {
        ra_offset: off as libc::off_t,
        ra_count: libc::c_int::try_from(len).unwrap_or(libc::c_int::MAX),
    };
    // SAFETY: `ra` lives across the call, which only reads it.
    match unsafe { libc::fcntl(f.as_raw_fd(), libc::F_RDADVISE, &ra) } {
        -1 => Err(io::Error::last_os_error()),
        _ => Ok(()),
    }
}

/// Opens `path` for reading and writing, creating it readable by the owner alone.
pub fn open_private(path: &Path) -> io::Result<File> {
    OpenOptions::new()
        .read(true)
        .write(true)
        .create(true)
        .truncate(false)
        .mode(0o600)
        .open(path)
}

fn id_of(m: &Metadata) -> FileId {
    let ns = |s: i64, n: i64| i128::from(s) * 1_000_000_000 + i128::from(n);
    FileId {
        dev: m.dev(),
        ino: m.ino(),
        size: m.size(),
        mtime_ns: ns(m.mtime(), m.mtime_nsec()),
        ctime_ns: ns(m.ctime(), m.ctime_nsec()),
    }
}

/// The identity of the open file (`fstat`).
pub fn file_identity(file: &File) -> io::Result<FileId> {
    Ok(id_of(&file.metadata()?))
}

/// The identity of what `path` names (`stat`).
pub fn path_identity(path: &Path) -> io::Result<FileId> {
    Ok(id_of(&std::fs::metadata(path)?))
}

/// [`path_identity`] for a caller that already holds the `stat`, which is not repeated.
pub fn listed_identity(_path: &Path, meta: &Metadata) -> io::Result<FileId> {
    Ok(id_of(meta))
}

/// An open file as a plain value, for a reader that cannot borrow the `File`.
pub type RawFile = RawFd;

pub fn raw_file(file: &File) -> RawFile {
    file.as_raw_fd()
}

/// The file behind `raw`, never closed here.
///
/// # Safety
/// The `File` that owns `raw` must outlive the result.
pub unsafe fn borrow_raw(raw: RawFile) -> ManuallyDrop<File> {
    // SAFETY: the caller keeps the owner alive, and `ManuallyDrop` never closes it.
    ManuallyDrop::new(unsafe { File::from_raw_fd(raw) })
}

/// Maps the first `len` (> 0) bytes of `file` read-only and private.
pub fn map_readonly(file: &File, len: usize) -> io::Result<*const u8> {
    // SAFETY: a fresh private read-only mapping of `len` bytes of an open file; checked below.
    let ptr = unsafe {
        libc::mmap(
            std::ptr::null_mut(),
            len,
            libc::PROT_READ,
            libc::MAP_PRIVATE,
            file.as_raw_fd(),
            0,
        )
    };
    if ptr == libc::MAP_FAILED {
        return Err(io::Error::last_os_error());
    }
    Ok(ptr.cast_const().cast())
}

/// # Safety
/// `ptr` and `len` must be one [`map_readonly`] call's, unmapped once.
pub unsafe fn unmap(ptr: *const u8, len: usize) {
    // SAFETY: the caller's contract is `munmap`'s.
    unsafe { libc::munmap(ptr.cast_mut().cast(), len) };
}

/// Registers fork handlers; whether they are in place.
pub fn at_fork(
    prepare: unsafe extern "C" fn(),
    parent: unsafe extern "C" fn(),
    child: unsafe extern "C" fn(),
) -> bool {
    // SAFETY: registration has no precondition; the handlers' safety is the caller's.
    unsafe { libc::pthread_atfork(Some(prepare), Some(parent), Some(child)) == 0 }
}

/// The soft limit on open files; None when unlimited or unreadable.
pub fn open_file_limit() -> Option<u64> {
    let mut lim = libc::rlimit {
        rlim_cur: 0,
        rlim_max: 0,
    };
    // SAFETY: getrlimit only writes the struct it is handed.
    let ok = unsafe { libc::getrlimit(libc::RLIMIT_NOFILE, &mut lim) } == 0;
    (ok && lim.rlim_cur != libc::RLIM_INFINITY).then_some(lim.rlim_cur)
}

pub fn host_name() -> Option<Vec<u8>> {
    let mut buf = [0u8; 256];
    // SAFETY: `buf` is writable for its length; gethostname NUL-terminates within it or fails.
    let rc = unsafe { libc::gethostname(buf.as_mut_ptr().cast(), buf.len()) };
    let end = buf.iter().position(|&c| c == 0).unwrap_or(buf.len());
    (rc == 0).then(|| buf[..end].to_vec())
}

/// Fills `buf` (at most 256 bytes) from the kernel's random source.
pub fn random_bytes(buf: &mut [u8]) -> io::Result<()> {
    #[cfg(not(target_os = "macos"))]
    // SAFETY: `buf` is writable for its length.
    let ok =
        unsafe { libc::getrandom(buf.as_mut_ptr().cast(), buf.len(), 0) } == buf.len() as isize;
    #[cfg(target_os = "macos")]
    // SAFETY: `buf` is writable for its length.
    let ok = unsafe { libc::getentropy(buf.as_mut_ptr().cast(), buf.len()) } == 0;
    if ok {
        Ok(())
    } else {
        Err(io::Error::last_os_error())
    }
}

/// RAM plus swap in bytes; None when it cannot be read.
#[cfg(not(target_os = "macos"))]
pub fn memory_bytes() -> Option<u128> {
    // SAFETY: an all-zero `sysinfo` is a valid value, and `sysinfo` writes only the struct it is
    // given.
    let (rc, s) = unsafe {
        let mut s: libc::sysinfo = std::mem::zeroed();
        (libc::sysinfo(&mut s), s)
    };
    let unit = u128::from(s.mem_unit.max(1));
    (rc == 0).then(|| (u128::from(s.totalram) + u128::from(s.totalswap)) * unit)
}

/// RAM plus the swap macOS has allocated so far (it grows its swap files on demand).
#[cfg(target_os = "macos")]
pub fn memory_bytes() -> Option<u128> {
    fn read<T: Copy>(name: &std::ffi::CStr) -> Option<T> {
        let mut v = std::mem::MaybeUninit::<T>::zeroed();
        let mut len = size_of::<T>();
        // SAFETY: `v` is writable for `len` bytes and `name` is NUL-terminated.
        let rc = unsafe {
            libc::sysctlbyname(
                name.as_ptr(),
                v.as_mut_ptr().cast(),
                &mut len,
                std::ptr::null_mut(),
                0,
            )
        };
        // SAFETY: zeroed plain data, and the call filled exactly `size_of::<T>()` bytes.
        (rc == 0 && len == size_of::<T>()).then(|| unsafe { v.assume_init() })
    }
    let ram: u64 = read(c"hw.memsize")?;
    let swap: libc::xsw_usage = read(c"vm.swapusage")?;
    Some(u128::from(ram) + u128::from(swap.xsu_total))
}
