//! The zip container as torch's `PyTorchStreamWriter` lays it out: every record stored, its data
//! starting on a 64-byte boundary (padded by an `FB` extra field in the local header), flags
//! `0x808` (UTF-8 name, CRC and sizes in a trailing data descriptor), then the central directory
//! and the end record. Difference from torch: the end record is the plain 32-bit one, so an
//! archive holds at most 65535 records and 4 GiB, and each record under 4 GiB; a larger payload is
//! refused before any byte of it is written. Records are streamed, the CRC computed on the way.

use super::error::{Error, Result};
use super::publish::{Counted, write_err};
use std::io::Write;

const LOCAL: u32 = 0x0403_4b50;
const CENTRAL: u32 = 0x0201_4b50;
const END: u32 = 0x0605_4b50;
const DESCRIPTOR: u32 = 0x0807_4b50;
/// `FB`, the extra-field tag torch pads with.
const PAD_TAG: u16 = 0x4246;
const ALIGN: u64 = 64;
/// UTF-8 name and a data descriptor.
const FLAGS: u16 = 0x808;
/// 1980-01-01 00:00:00 in MS-DOS form.
const DOS_DATE: u16 = (1 << 5) | 1;
const MAX: u64 = u32::MAX as u64;

struct Entry {
    name: String,
    crc: u32,
    size: u32,
    offset: u32,
}

pub struct Zip<'w, W: Write> {
    out: &'w mut W,
    pos: u64,
    entries: Vec<Entry>,
}

impl<'w, W: Write> Zip<'w, W> {
    pub fn new(out: &'w mut W) -> Self {
        Zip {
            out,
            pos: 0,
            entries: Vec::new(),
        }
    }

    /// Bytes written so far.
    pub fn position(&self) -> u64 {
        self.pos
    }

    /// The CRC-32 of each record written so far, in order.
    pub fn crcs(&self) -> impl Iterator<Item = u32> + '_ {
        self.entries.iter().map(|e| e.crc)
    }

    /// One stored record `name` of exactly `size` bytes, which `body` writes.
    pub fn record(
        &mut self,
        name: &str,
        size: u64,
        body: impl FnOnce(&mut Counted<&mut W>) -> Result<()>,
    ) -> Result<()> {
        let werr = write_err("the archive");
        let header = 30 + name.len() as u64;
        if size > MAX
            || self.pos + header + ALIGN + size + 16 > MAX
            || name.len() > u16::MAX as usize
        {
            return Err(Error::Unsupported(format!(
                "record {name:?} of {size} bytes at offset {} does not fit a 32-bit zip \
                 (records and the archive stay under 4 GiB)",
                self.pos
            )));
        }
        if self.entries.len() >= u16::MAX as usize {
            return Err(Error::Unsupported(format!(
                "an archive holds at most {} records",
                u16::MAX
            )));
        }
        let mut extra = (ALIGN - (self.pos + header) % ALIGN) % ALIGN;
        if extra != 0 && extra < 4 {
            extra += ALIGN;
        }
        let mut h = Vec::with_capacity(header as usize + extra as usize);
        h.extend(LOCAL.to_le_bytes());
        h.extend([0, 0]); // version needed, as torch writes it
        h.extend(FLAGS.to_le_bytes());
        h.extend([0, 0]); // stored
        h.extend(0u16.to_le_bytes()); // time
        h.extend(DOS_DATE.to_le_bytes());
        h.extend([0; 12]); // CRC and sizes follow the data
        h.extend((name.len() as u16).to_le_bytes());
        h.extend((extra as u16).to_le_bytes());
        h.extend(name.as_bytes());
        if extra != 0 {
            h.extend(PAD_TAG.to_le_bytes());
            h.extend(((extra - 4) as u16).to_le_bytes());
            h.extend(std::iter::repeat_n(b'Z', extra as usize - 4));
        }
        self.out.write_all(&h).map_err(&werr)?;
        let offset = self.pos as u32;
        let mut counted = Counted::with_crc(&mut *self.out);
        body(&mut counted)?;
        let (n, crc) = (counted.n, counted.crc.as_ref().map_or(0, flate2::Crc::sum));
        if n != size {
            return Err(Error::Runtime(format!(
                "record {name:?} wrote {n} bytes, declared {size}"
            )));
        }
        let mut d = Vec::with_capacity(16);
        d.extend(DESCRIPTOR.to_le_bytes());
        d.extend(crc.to_le_bytes());
        d.extend((size as u32).to_le_bytes());
        d.extend((size as u32).to_le_bytes());
        self.out.write_all(&d).map_err(&werr)?;
        self.pos += h.len() as u64 + size + d.len() as u64;
        self.entries.push(Entry {
            name: name.to_owned(),
            crc,
            size: size as u32,
            offset,
        });
        Ok(())
    }

    /// The central directory and the end record; returns the archive's length.
    pub fn finish(self) -> Result<u64> {
        let werr = write_err("the archive");
        let mut c = Vec::new();
        for e in &self.entries {
            c.extend(CENTRAL.to_le_bytes());
            c.extend([0; 4]); // made by, version needed
            c.extend(FLAGS.to_le_bytes());
            c.extend([0, 0]);
            c.extend(0u16.to_le_bytes());
            c.extend(DOS_DATE.to_le_bytes());
            c.extend(e.crc.to_le_bytes());
            c.extend(e.size.to_le_bytes());
            c.extend(e.size.to_le_bytes());
            c.extend((e.name.len() as u16).to_le_bytes());
            c.extend([0; 12]); // extra, comment, disk, internal attributes, external attributes
            c.extend(e.offset.to_le_bytes());
            c.extend(e.name.as_bytes());
        }
        if self.pos + c.len() as u64 + 22 > MAX {
            return Err(Error::Unsupported(
                "the archive's central directory does not fit a 32-bit zip".into(),
            ));
        }
        let n = self.entries.len() as u16;
        let dir = c.len() as u32;
        c.extend(END.to_le_bytes());
        c.extend([0; 4]);
        c.extend(n.to_le_bytes());
        c.extend(n.to_le_bytes());
        c.extend(dir.to_le_bytes());
        c.extend((self.pos as u32).to_le_bytes());
        c.extend([0, 0]);
        self.out.write_all(&c).map_err(&werr)?;
        Ok(self.pos + c.len() as u64)
    }
}
