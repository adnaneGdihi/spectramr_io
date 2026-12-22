//! Short runs of a raw array file (`.npy`, volume bodies) collected for one read of their span.

use super::error::Result;
use super::uninit;
use std::fs::File;
use std::mem::MaybeUninit;
use std::os::unix::fs::FileExt;

/// Largest span of one group read shared by short runs.
const WINDOW: usize = 64 << 10;
/// Runs shorter than this that lie within this of the previous run, on either side, join its group.
const SMALL_RUN: usize = 4 << 10;
/// Runs one group holds at most.
const MAX_GROUP: usize = 4096;
/// A group is read as one span only from this many runs on.
const MIN_GROUP: usize = 3;

/// Short runs of `len` bytes collected for one read of their span `[lo, hi)`; `at` is where the
/// first lands in the output. A reversed axis yields descending runs, which share a span as well.
#[derive(Default)]
pub(super) struct Group {
    lo: usize,
    hi: usize,
    len: usize,
    at: usize,
    starts: Vec<usize>,
    buf: Vec<u8>,
}

impl Group {
    /// Whether the run `(lo, len)` extends this group.
    pub fn takes(&self, lo: usize, len: usize) -> bool {
        let near = |&last: &usize| lo.abs_diff(last) <= SMALL_RUN + len;
        len == self.len
            && len < SMALL_RUN
            && self.starts.len() < MAX_GROUP
            && self.starts.last().is_some_and(near)
            && self.hi.max(lo + len) - self.lo.min(lo) <= WINDOW
    }

    /// Adds the run `(lo, len)`, which lands at `at`; an empty group starts with it.
    pub fn push(&mut self, lo: usize, len: usize, at: usize) {
        if self.starts.is_empty() {
            (self.lo, self.hi, self.len, self.at) = (lo, lo + len, len, at);
        }
        (self.lo, self.hi) = (self.lo.min(lo), self.hi.max(lo + len));
        self.starts.push(lo);
    }

    /// Reads the group's runs into `out` (its runs are consecutive there) and empties it.
    pub fn flush(&mut self, f: &File, base: u64, out: &mut [MaybeUninit<u8>]) -> Result<()> {
        let n = self.starts.len();
        if n >= MIN_GROUP {
            self.buf.resize(self.hi - self.lo, 0);
            f.read_exact_at(&mut self.buf, base + self.lo as u64)?;
            for (i, &s) in self.starts.iter().enumerate() {
                let (o, at) = (s - self.lo, self.at + i * self.len);
                uninit::copy_from(&mut out[at..at + self.len], &self.buf[o..o + self.len]);
            }
        } else {
            for (i, &s) in self.starts.iter().enumerate() {
                let at = self.at + i * self.len;
                uninit::pread_exact_par(f, &mut out[at..at + self.len], base + s as u64)?;
            }
        }
        self.starts.clear();
        Ok(())
    }
}
