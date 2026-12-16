//! Short `.npy` runs collected for one read of their span.

use super::error::Result;
use super::uninit;
use std::fs::File;
use std::mem::MaybeUninit;
use std::os::unix::fs::FileExt;

/// Largest span of one group read shared by short runs.
const WINDOW: usize = 64 << 10;
/// Runs shorter than this that start within this of the previous run's end join its group.
const SMALL_RUN: usize = 4 << 10;
/// Runs one group holds at most.
const MAX_GROUP: usize = 4096;
/// A group is read as one span only from this many runs on.
const MIN_GROUP: usize = 3;

/// Short runs collected for one read of their span; `at` is where the first lands in the output.
#[derive(Default)]
pub(super) struct Group {
    pub lo: usize,
    pub len: usize,
    pub at: usize,
    pub offs: Vec<u32>,
    buf: Vec<u8>,
}

impl Group {
    fn end(&self) -> usize {
        self.lo + self.offs.last().map_or(0, |&o| o as usize) + self.len
    }

    /// Whether the run `(lo, len)` extends this group.
    pub fn takes(&self, lo: usize, len: usize) -> bool {
        !self.offs.is_empty()
            && len == self.len
            && len < SMALL_RUN
            && self.offs.len() < MAX_GROUP
            && lo >= self.end()
            && lo - self.end() <= SMALL_RUN
            && lo + len - self.lo <= WINDOW
    }

    /// Reads the group's runs into `out` (its runs are consecutive there) and empties it.
    pub fn flush(&mut self, f: &File, base: u64, out: &mut [MaybeUninit<u8>]) -> Result<()> {
        let n = self.offs.len();
        if n >= MIN_GROUP {
            self.buf.resize(self.end() - self.lo, 0);
            f.read_exact_at(&mut self.buf, base + self.lo as u64)?;
            for (i, &o) in self.offs.iter().enumerate() {
                let (o, at) = (o as usize, self.at + i * self.len);
                uninit::copy_from(&mut out[at..at + self.len], &self.buf[o..o + self.len]);
            }
        } else {
            for (i, &o) in self.offs.iter().enumerate() {
                let at = self.at + i * self.len;
                let src = base + (self.lo + o as usize) as u64;
                uninit::pread_exact_par(f, &mut out[at..at + self.len], src)?;
            }
        }
        self.offs.clear();
        Ok(())
    }
}
