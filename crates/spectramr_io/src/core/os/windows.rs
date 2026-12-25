//! Windows. Compile-checked only: no test has run on it.

use super::super::read_cache_store::FileId;
use std::fs::{File, Metadata, OpenOptions};
use std::io::{self, ErrorKind};
use std::mem::{ManuallyDrop, MaybeUninit};
use std::os::windows::fs::OpenOptionsExt;
use std::os::windows::io::{AsRawHandle, FromRawHandle, RawHandle};
use std::path::Path;
use windows_sys::Win32::Foundation::{CloseHandle, ERROR_HANDLE_EOF, HANDLE};
use windows_sys::Win32::Security::Cryptography::{
    BCRYPT_USE_SYSTEM_PREFERRED_RNG, BCryptGenRandom,
};
use windows_sys::Win32::Storage::FileSystem::{
    BY_HANDLE_FILE_INFORMATION, FILE_BASIC_INFO, FILE_FLAG_BACKUP_SEMANTICS, FileBasicInfo,
    GetFileInformationByHandle, GetFileInformationByHandleEx, ReadFile,
};
use windows_sys::Win32::System::IO::OVERLAPPED;
use windows_sys::Win32::System::Memory::{
    CreateFileMappingW, FILE_MAP_READ, MEMORY_MAPPED_VIEW_ADDRESS, MapViewOfFile, PAGE_READONLY,
    UnmapViewOfFile,
};
use windows_sys::Win32::System::SystemInformation::{GlobalMemoryStatusEx, MEMORYSTATUSEX};

/// One positional read into memory that may be uninitialised. It moves the file cursor, unlike
/// `pread`; no reader here mixes cursor reads with positional ones on one handle.
pub fn pread(file: &File, out: &mut [MaybeUninit<u8>], offset: u64) -> io::Result<usize> {
    // SAFETY: an all-zero OVERLAPPED is valid; the offset fields are set below.
    let mut at: OVERLAPPED = unsafe { std::mem::zeroed() };
    at.Anonymous.Anonymous.Offset = offset as u32;
    at.Anonymous.Anonymous.OffsetHigh = (offset >> 32) as u32;
    let want = u32::try_from(out.len()).unwrap_or(u32::MAX);
    let mut got = 0;
    // SAFETY: `out` is writable for `want` bytes; the handle is synchronous, so `at` and `got`
    // are not used after the call returns.
    let ok = unsafe {
        ReadFile(
            file.as_raw_handle() as HANDLE,
            out.as_mut_ptr().cast(),
            want,
            &mut got,
            &mut at,
        )
    };
    if ok != 0 {
        return Ok(got as usize);
    }
    let e = io::Error::last_os_error();
    match e.raw_os_error() {
        Some(c) if c as u32 == ERROR_HANDLE_EOF => Ok(0),
        _ => Err(e),
    }
}

/// The unix `FileExt` reads this crate uses.
pub trait FileExt {
    fn read_at(&self, buf: &mut [u8], offset: u64) -> io::Result<usize>;

    fn read_exact_at(&self, mut buf: &mut [u8], mut offset: u64) -> io::Result<()> {
        while !buf.is_empty() {
            match self.read_at(buf, offset) {
                Ok(0) => {
                    return Err(io::Error::new(
                        ErrorKind::UnexpectedEof,
                        "failed to fill whole buffer",
                    ));
                }
                Ok(n) => {
                    buf = &mut buf[n..];
                    offset += n as u64;
                }
                Err(e) if e.kind() == ErrorKind::Interrupted => {}
                Err(e) => return Err(e),
            }
        }
        Ok(())
    }
}

impl FileExt for File {
    fn read_at(&self, buf: &mut [u8], offset: u64) -> io::Result<usize> {
        std::os::windows::fs::FileExt::seek_read(self, buf, offset)
    }
}

/// Windows has no per-range read-ahead hint for an ordinary handle.
pub const HAS_WILLNEED: bool = false;

pub fn advise_willneed(_f: &File, _off: u64, _len: u64) -> io::Result<()> {
    Ok(())
}

/// Opens `path` for reading and writing, creating it with the directory's inherited ACL.
pub fn open_private(path: &Path) -> io::Result<File> {
    OpenOptions::new()
        .read(true)
        .write(true)
        .create(true)
        .truncate(false)
        .open(path)
}

/// 100 ns ticks since 1601 as nanoseconds since the Unix epoch.
fn unix_ns(ticks: i64) -> i128 {
    (i128::from(ticks) - 116_444_736_000_000_000) * 100
}

/// Volume serial and file index stand for dev and inode, `ChangeTime` for ctime.
pub fn file_identity(file: &File) -> io::Result<FileId> {
    let h = file.as_raw_handle() as HANDLE;
    // SAFETY: both structs are plain data the calls fill; the handle is open.
    let (info, basic) = unsafe {
        let mut info: BY_HANDLE_FILE_INFORMATION = std::mem::zeroed();
        let mut basic: FILE_BASIC_INFO = std::mem::zeroed();
        if GetFileInformationByHandle(h, &mut info) == 0
            || GetFileInformationByHandleEx(
                h,
                FileBasicInfo,
                (&raw mut basic).cast(),
                size_of::<FILE_BASIC_INFO>() as u32,
            ) == 0
        {
            return Err(io::Error::last_os_error());
        }
        (info, basic)
    };
    let wide = |hi: u32, lo: u32| (u64::from(hi) << 32) | u64::from(lo);
    Ok(FileId {
        dev: u64::from(info.dwVolumeSerialNumber),
        ino: wide(info.nFileIndexHigh, info.nFileIndexLow),
        size: wide(info.nFileSizeHigh, info.nFileSizeLow),
        mtime_ns: unix_ns(basic.LastWriteTime),
        ctime_ns: unix_ns(basic.ChangeTime),
    })
}

pub fn path_identity(path: &Path) -> io::Result<FileId> {
    // Access mode 0 reads metadata only; backup semantics lets a directory open.
    let f = OpenOptions::new()
        .access_mode(0)
        .custom_flags(FILE_FLAG_BACKUP_SEMANTICS)
        .open(path)?;
    file_identity(&f)
}

/// A directory listing's metadata lacks the file index, so the file is opened again.
pub fn listed_identity(path: &Path, _meta: &Metadata) -> io::Result<FileId> {
    path_identity(path)
}

/// An open file as a plain value, for a reader that cannot borrow the `File`.
#[derive(Clone, Copy)]
pub struct RawFile(RawHandle);

// SAFETY: a file handle is a kernel object name, usable from any thread.
unsafe impl Send for RawFile {}
unsafe impl Sync for RawFile {}

pub fn raw_file(file: &File) -> RawFile {
    RawFile(file.as_raw_handle())
}

/// The file behind `raw`, never closed here.
///
/// # Safety
/// The `File` that owns `raw` must outlive the result.
pub unsafe fn borrow_raw(raw: RawFile) -> ManuallyDrop<File> {
    // SAFETY: the caller keeps the owner alive, and `ManuallyDrop` never closes it.
    ManuallyDrop::new(unsafe { File::from_raw_handle(raw.0) })
}

/// Maps the first `len` (> 0) bytes of `file` read-only.
pub fn map_readonly(file: &File, len: usize) -> io::Result<*const u8> {
    // SAFETY: an open file and no name; the mapping handle is closed once the view holds it.
    unsafe {
        let mapping = CreateFileMappingW(
            file.as_raw_handle() as HANDLE,
            std::ptr::null(),
            PAGE_READONLY,
            0,
            0,
            std::ptr::null(),
        );
        if mapping.is_null() {
            return Err(io::Error::last_os_error());
        }
        let view = MapViewOfFile(mapping, FILE_MAP_READ, 0, 0, len);
        let failed = view.Value.is_null().then(io::Error::last_os_error);
        CloseHandle(mapping);
        match failed {
            Some(e) => Err(e),
            None => Ok(view.Value.cast_const().cast()),
        }
    }
}

/// # Safety
/// `ptr` must be one [`map_readonly`] call's, unmapped once.
pub unsafe fn unmap(ptr: *const u8, _len: usize) {
    let view = MEMORY_MAPPED_VIEW_ADDRESS {
        Value: ptr.cast_mut().cast(),
    };
    // SAFETY: the caller's contract is `UnmapViewOfFile`'s.
    unsafe { UnmapViewOfFile(view) };
}

/// Windows has no fork, so nothing can inherit a half-held lock.
pub fn at_fork(
    _prepare: unsafe extern "C" fn(),
    _parent: unsafe extern "C" fn(),
    _child: unsafe extern "C" fn(),
) -> bool {
    true
}

/// Windows limits handles far above what the cache keeps.
pub fn open_file_limit() -> Option<u64> {
    None
}

pub fn host_name() -> Option<Vec<u8>> {
    std::env::var("COMPUTERNAME").ok().map(String::into_bytes)
}

pub fn random_bytes(buf: &mut [u8]) -> io::Result<()> {
    let len = u32::try_from(buf.len()).map_err(|_| io::Error::from(ErrorKind::InvalidInput))?;
    // SAFETY: `buf` is writable for `len` bytes; the flag takes a null algorithm handle.
    let status = unsafe {
        BCryptGenRandom(
            std::ptr::null_mut(),
            buf.as_mut_ptr(),
            len,
            BCRYPT_USE_SYSTEM_PREFERRED_RNG,
        )
    };
    if status == 0 {
        Ok(())
    } else {
        Err(io::Error::other(format!("BCryptGenRandom: {status:#x}")))
    }
}

/// The commit limit (RAM plus page files).
pub fn memory_bytes() -> Option<u128> {
    // SAFETY: the struct is plain data with its own size set, which the call requires.
    let (ok, s) = unsafe {
        let mut s: MEMORYSTATUSEX = std::mem::zeroed();
        s.dwLength = size_of::<MEMORYSTATUSEX>() as u32;
        (GlobalMemoryStatusEx(&mut s), s)
    };
    (ok != 0).then_some(u128::from(s.ullTotalPageFile))
}
