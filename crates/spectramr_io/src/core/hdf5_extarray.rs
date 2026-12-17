//! Checksum verification of an extensible-array chunk index (a dataset with one unlimited axis
//! under `libver='latest'`). `hdf5-reader` collects the entries but verifies only the header,
//! so the index block, the secondary blocks and the data blocks (and the initialized pages of
//! paged ones) are checked here, as libhdf5 does before it trusts an address. The block sizes
//! follow `H5EA__hdr_init`: super block `u` holds `2^(u/2)` data blocks of
//! `data_blk_min_elmts * 2^ceil(u/2)` elements.
//!
//! Peak memory: one block.

use super::hdf5::{Error, Result};
use super::hdf5_index::{check, read};
use hdf5_reader::Hdf5File;

struct Header {
    entry: u64,
    max_bits: u32,
    idx_elmts: u64,
    min_elmts: u64,
    min_ptrs: u64,
    page_bits: u32,
    index_block: u64,
    o: u64,
}

fn bad(what: &str) -> Error {
    Error::Io(format!("extensible-array chunk index: {what}"))
}

fn parse(h5: &Hdf5File, at: u64) -> Result<Header> {
    let sb = h5.superblock();
    let (o, l) = (u64::from(sb.offset_size), u64::from(sb.length_size));
    let len = 4 + 8 + 6 * l + o + 4;
    let b = read(h5, at, len)?;
    if &b[..4] != b"EAHD" {
        return Err(bad("header signature mismatch"));
    }
    check(&b, "header")?;
    let at_o = (12 + 6 * l) as usize;
    let index_block = super::le::uint(&b[at_o..at_o + o as usize]);
    let (min_elmts, min_ptrs) = (u64::from(b[9]), u64::from(b[10]));
    if !min_elmts.is_power_of_two() || !min_ptrs.is_power_of_two() || b[7] > 64 {
        return Err(bad("invalid creation parameters"));
    }
    Ok(Header {
        entry: u64::from(b[6]),
        max_bits: u32::from(b[7]),
        idx_elmts: u64::from(b[8]),
        min_elmts,
        min_ptrs,
        page_bits: u32::from(b[11]),
        index_block,
        o,
    })
}

impl Header {
    fn undefined(&self, a: u64) -> bool {
        a == u64::MAX >> (64 - 8 * self.o)
    }

    /// `(elements per data block, data blocks)` of super block `u`.
    fn sblock(&self, u: u32) -> (u64, u64) {
        (self.min_elmts << u.div_ceil(2), 1 << (u / 2))
    }

    fn nsblks(&self) -> Result<u32> {
        self.max_bits
            .checked_sub(self.min_elmts.trailing_zeros())
            .map(|n| n + 1)
            .ok_or_else(|| bad("invalid creation parameters"))
    }

    /// Prefix of a data or secondary block: signature, version, client, header address, offset.
    fn prefix(&self) -> u64 {
        6 + self.o + u64::from(self.max_bits.div_ceil(8))
    }

    fn page(&self) -> u64 {
        if self.page_bits == 0 {
            0
        } else {
            1 << self.page_bits
        }
    }

    /// Pages per data block of `n` elements, 0 when it is not paged.
    fn pages(&self, n: u64) -> u64 {
        match self.page() {
            0 => 0,
            p if n <= p => 0,
            p => n.div_ceil(p),
        }
    }

    /// A data block of `n` elements; `bitmap` says which pages were written (all when `None`).
    fn data_block(
        &self,
        h5: &Hdf5File,
        at: u64,
        n: u64,
        bitmap: Option<&dyn Fn(u64) -> bool>,
    ) -> Result<()> {
        let prefix = self.prefix();
        let pages = self.pages(n);
        if pages == 0 {
            let b = read(h5, at, prefix + n * self.entry + 4)?;
            return check_block(&b, b"EADB", "data block");
        }
        check_block(&read(h5, at, prefix + 4)?, b"EADB", "data block prefix")?;
        let step = self.page() * self.entry + 4;
        for p in 0..pages {
            if bitmap.is_none_or(|f| f(p)) {
                check(
                    &read(h5, at + prefix + 4 + p * step, step)?,
                    "data block page",
                )?;
            }
        }
        Ok(())
    }

    fn secondary(&self, h5: &Hdf5File, at: u64, u: u32) -> Result<()> {
        let (n, blocks) = self.sblock(u);
        let pages = self.pages(n);
        let map = blocks * pages.div_ceil(8);
        let len = self.prefix() + map + blocks * self.o + 4;
        let b = read(h5, at, len)?;
        check_block(&b, b"EASB", "secondary block")?;
        let (bits, addrs) = b[self.prefix() as usize..].split_at(map as usize);
        for d in 0..blocks {
            let a = super::le::uint(&addrs[(d * self.o) as usize..][..self.o as usize]);
            if self.undefined(a) {
                continue;
            }
            let init = |p: u64| {
                let bit = (d * pages + p) as usize;
                bits.get(bit / 8)
                    .is_some_and(|x| x & (0x80 >> (bit % 8)) != 0)
            };
            self.data_block(h5, a, n, Some(&init))?;
        }
        Ok(())
    }
}

fn check_block(b: &[u8], sig: &[u8; 4], what: &str) -> Result<()> {
    if &b[..4] != sig {
        return Err(bad(&format!("{what} signature mismatch")));
    }
    check(b, what)
}

/// Verifies every block of the extensible array whose header is at `at`.
pub fn verify_extensible_array(h5: &Hdf5File, at: u64) -> Result<()> {
    let h = parse(h5, at)?;
    if h.undefined(h.index_block) {
        return Ok(());
    }
    let nsblks = h.nsblks()?;
    let direct = (2 * h.min_ptrs.trailing_zeros()).min(nsblks);
    let ptrs = 2 * (h.min_ptrs - 1);
    let len = 6 + h.o + h.idx_elmts * h.entry + ptrs * h.o + u64::from(nsblks - direct) * h.o + 4;
    let ib = read(h5, h.index_block, len)?;
    check_block(&ib, b"EAIB", "index block")?;
    let mut pos = (6 + h.o + h.idx_elmts * h.entry) as usize;
    let addr = |pos: &mut usize| {
        let a = super::le::uint(&ib[*pos..*pos + h.o as usize]);
        *pos += h.o as usize;
        a
    };
    for u in 0..direct {
        let (n, blocks) = h.sblock(u);
        for _ in 0..blocks {
            let a = addr(&mut pos);
            if !h.undefined(a) {
                h.data_block(h5, a, n, None)?;
            }
        }
    }
    for u in direct..nsblks {
        let a = addr(&mut pos);
        if !h.undefined(a) {
            h.secondary(h5, a, u)?;
        }
    }
    Ok(())
}
