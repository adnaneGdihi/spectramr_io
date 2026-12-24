//! Variable-length payloads of an ISMRMRD table, read from their global heap collections with
//! `pread` and parsed by hdf5-reader's public `GlobalHeapCollection::parse`. One collection is
//! held at a time and dropped with the reader, so nothing outlives the call (the library's own
//! resolver keeps up to 64 MiB of collections per open file for the life of the handle cache).
//!
//! Every size comes from the file and is checked against the file length, with checked
//! arithmetic, before the buffer it sizes is allocated.

use super::error::{Error, Result};
use super::ismrmrd_head::VRef;
use hdf5_reader::global_heap::GlobalHeapCollection;
use hdf5_reader::io::Cursor;
use std::fs::File;
use std::os::unix::fs::FileExt;

pub struct Heap<'a> {
    file: &'a File,
    file_len: u64,
    base: u64,
    offset_size: u8,
    length_size: u8,
    buf: Vec<u8>,
    cur: Option<(u64, GlobalHeapCollection)>,
}

fn corrupt(msg: String) -> Error {
    Error::Io(format!("corrupt ISMRMRD file: {msg}"))
}

impl<'a> Heap<'a> {
    pub fn new(file: &'a File, file_len: u64, base: u64, offset_size: u8, length_size: u8) -> Self {
        Heap {
            file,
            file_len,
            base,
            offset_size,
            length_size,
            buf: Vec::new(),
            cur: None,
        }
    }

    /// A second reader of the same file with its own buffer, for another thread.
    pub fn fresh(&self) -> Heap<'a> {
        Heap::new(
            self.file,
            self.file_len,
            self.base,
            self.offset_size,
            self.length_size,
        )
    }

    fn pread(&self, at: u64, buf: &mut [u8]) -> Result<()> {
        at.checked_add(buf.len() as u64)
            .filter(|&e| e <= self.file_len)
            .ok_or_else(|| {
                corrupt(format!(
                    "read {at}+{} past EOF {}",
                    buf.len(),
                    self.file_len
                ))
            })?;
        self.file.read_exact_at(buf, at).map_err(Error::from)
    }

    fn load(&mut self, addr: u64) -> Result<()> {
        if self.cur.as_ref().is_some_and(|(a, _)| *a == addr) {
            return Ok(());
        }
        self.cur = None;
        let at = self
            .base
            .checked_add(addr)
            .ok_or_else(|| corrupt(format!("heap address {addr:#x} overflows")))?;
        let ls = usize::from(self.length_size);
        if !matches!(ls, 2 | 4 | 8) {
            return Err(corrupt(format!("length size {ls}")));
        }
        let mut head = [0u8; 16];
        self.pread(at, &mut head[..8 + ls])?;
        let mut w = [0u8; 8];
        w[..ls].copy_from_slice(&head[8..8 + ls]);
        let size = u64::from_le_bytes(w);
        // Sized against the file before the buffer grows: a collection lies inside the file.
        if size < (8 + ls) as u64 || at.checked_add(size).is_none_or(|e| e > self.file_len) {
            return Err(corrupt(format!(
                "global heap collection at {at:#x} declares {size} bytes; the file has {}",
                self.file_len
            )));
        }
        let mut buf = std::mem::take(&mut self.buf);
        // Only growth is zeroed; the read overwrites every byte.
        buf.resize(size as usize, 0);
        self.pread(at, &mut buf)?;
        let parsed =
            GlobalHeapCollection::parse(&mut Cursor::new(&buf), self.offset_size, self.length_size)
                .map_err(|e| corrupt(format!("global heap collection at {at:#x}: {e}")))?;
        self.buf = buf;
        self.cur = Some((addr, parsed));
        Ok(())
    }

    /// The first `bytes` bytes of the object `r` points to. `r.count` was already checked to
    /// equal the length the header implies; an object shorter than that is corrupt.
    pub fn object(&mut self, r: &VRef, bytes: usize) -> Result<&[u8]> {
        if bytes == 0 {
            return Ok(&[]);
        }
        let undefined = Some(r.addr)
            == u64::MAX.checked_shr(64u32.saturating_sub(8 * u32::from(self.offset_size)));
        let index = u16::try_from(r.index)
            .ok()
            .filter(|&i| i != 0 && !undefined);
        let Some(index) = index else {
            return Err(corrupt(format!("vlen reference {r:?} points nowhere")));
        };
        self.load(r.addr)?;
        let Some((_, c)) = self.cur.as_ref() else {
            return Err(corrupt("global heap collection did not load".into()));
        };
        let obj = c
            .get_object(index)
            .ok_or_else(|| corrupt(format!("heap object {index} missing at {:#x}", r.addr)))?;
        obj.data.get(..bytes).ok_or_else(|| {
            corrupt(format!(
                "heap object {index} at {:#x} holds {} of {bytes} bytes",
                r.addr,
                obj.data.len()
            ))
        })
    }
}
