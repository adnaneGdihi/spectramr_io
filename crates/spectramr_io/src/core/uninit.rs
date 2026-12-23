//! Decoding into memory that is not yet initialised. The binding allocates the output with
//! `numpy.empty`, so a whole-array read writes each byte once (no zero fill, no second pass over
//! the output). A `&mut [u8]` may only cover initialised bytes, so the readers that decode
//! straight into the output take `&mut [MaybeUninit<u8>]` and write through `pread` or a copy.

use std::fs::File;
use std::io::{self, ErrorKind};
use std::mem::MaybeUninit;
use std::os::unix::io::AsRawFd;

/// Fills all of `out` from `file` at `offset`. `pread` writes into the buffer and never reads
/// it, so the buffer may hold uninitialised bytes. A short file is `UnexpectedEof`.
pub fn pread_exact(file: &File, out: &mut [MaybeUninit<u8>], mut offset: u64) -> io::Result<()> {
    let fd = file.as_raw_fd();
    let mut done = 0;
    while done < out.len() {
        let rest = &mut out[done..];
        let off = libc::off_t::try_from(offset)
            .map_err(|_| io::Error::new(ErrorKind::InvalidInput, "file offset exceeds i64"))?;
        // SAFETY: `rest` is `rest.len()` bytes of memory the caller owns for the call; the kernel
        // writes at most that many bytes into it and nothing else is touched.
        let n = unsafe { libc::pread(fd, rest.as_mut_ptr().cast(), rest.len(), off) };
        match usize::try_from(n) {
            Ok(0) => {
                return Err(io::Error::new(ErrorKind::UnexpectedEof, "short read"));
            }
            Ok(n) => {
                done += n;
                offset += n as u64;
            }
            Err(_) => {
                let e = io::Error::last_os_error();
                if e.kind() != ErrorKind::Interrupted {
                    return Err(e);
                }
            }
        }
    }
    Ok(())
}

/// [`pread_exact_par`] into initialised bytes.
pub fn read_exact_at_par(file: &File, out: &mut [u8], offset: u64) -> io::Result<()> {
    // SAFETY: it stores only bytes read from the file, so `out` stays initialised.
    pread_exact_par(file, unsafe { as_uninit(out) }, offset)
}

/// The `len` bytes of `out` at `at`, and the offset just past them; an error when they do not fit.
pub fn slot(
    out: &mut [MaybeUninit<u8>],
    at: usize,
    len: usize,
) -> io::Result<(&mut [MaybeUninit<u8>], usize)> {
    let end = at.checked_add(len);
    match end.and_then(|e| Some((out.get_mut(at..e)?, e))) {
        Some(slot) => Ok(slot),
        None => Err(io::Error::new(
            ErrorKind::InvalidInput,
            "selection is larger than the output",
        )),
    }
}

/// Every byte of an output of `len` bytes was written, the guard before it is read as data.
pub fn ensure_filled(written: usize, len: usize) -> io::Result<()> {
    if written == len {
        return Ok(());
    }
    Err(io::Error::new(
        ErrorKind::InvalidInput,
        "selection does not fill the output",
    ))
}

/// Copies `src` into `out`, which must have the same length.
pub fn copy_from(out: &mut [MaybeUninit<u8>], src: &[u8]) {
    assert_eq!(out.len(), src.len(), "copy_from: length mismatch");
    // SAFETY: both are valid for `len` bytes and cannot overlap (one is a `&mut`). The copy only
    // writes `out`, so its uninitialised bytes are never read.
    unsafe { std::ptr::copy_nonoverlapping(src.as_ptr(), out.as_mut_ptr().cast(), src.len()) }
}

/// `out` viewed as initialised bytes.
///
/// # Safety
/// Every byte of `out` must have been written before the call.
pub unsafe fn assume_init(out: &mut [MaybeUninit<u8>]) -> &mut [u8] {
    // SAFETY: MaybeUninit<u8> has the layout of u8, and the caller guarantees initialisation.
    unsafe { &mut *(out as *mut [MaybeUninit<u8>] as *mut [u8]) }
}

/// An initialised byte buffer viewed as possibly-uninitialised, for the shared decode path.
///
/// # Safety
/// Writes through the view must store initialised bytes. Safe code could otherwise store
/// `MaybeUninit::uninit()` and leave `out` holding uninitialised bytes it still reads as `u8`.
pub unsafe fn as_uninit(out: &mut [u8]) -> &mut [MaybeUninit<u8>] {
    // SAFETY: a `u8` is a valid `MaybeUninit<u8>`, and the view keeps the same length and lifetime.
    unsafe { &mut *(out as *mut [u8] as *mut [MaybeUninit<u8>]) }
}

/// Bytes each thread of [`pread_exact_par`] gets at least; below two of these the read is one call.
pub const PAR_READ_PIECE: usize = 4 << 20;

/// [`pread_exact`] split into contiguous pieces read on scoped threads (the `scoped_par` count,
/// 1 in a loader worker). The kernel copy out of the page cache, or the NFS round trips, then run
/// on several cores; every byte comes from the same file offset, so the result does not depend
/// on the thread count.
pub fn pread_exact_par(file: &File, out: &mut [MaybeUninit<u8>], offset: u64) -> io::Result<()> {
    // A short read stays one call and does not fix the thread count (`scoped_par::threads`).
    if out.len() < 2 * PAR_READ_PIECE {
        return pread_exact(file, out, offset);
    }
    let threads = super::scoped_par::threads()
        .map_err(|e| io::Error::new(ErrorKind::InvalidInput, e.0))?
        .min(out.len() / PAR_READ_PIECE);
    if threads <= 1 {
        return pread_exact(file, out, offset);
    }
    super::scoped_par::try_for_each_run(out, PAR_READ_PIECE, threads, |first, run| {
        pread_exact(file, run, offset + (first * PAR_READ_PIECE) as u64)
    })
}
