//! Short runs of a raw array file (`.npy`, volume bodies) collected for one read of their span.

use super::error::Result;
use super::select_lines::Lines;
use super::uninit;
use std::fs::File;
use std::mem::MaybeUninit;
use std::os::unix::fs::FileExt;

/// Largest span of one group read shared by short runs.
pub(super) const WINDOW: usize = 64 << 10;
/// Runs shorter than this that lie within this of the previous run, on either side, join its group.
pub(super) const SMALL_RUN: usize = 4 << 10;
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

    /// Reads the group's runs into `out` (its runs are consecutive there) and empties it. With
    /// `lines`, each run is a covering line and only its selected elements go to `out`, which the
    /// caller has initialised.
    pub fn flush(
        &mut self,
        f: &File,
        base: u64,
        lines: Option<&Lines>,
        out: &mut [MaybeUninit<u8>],
    ) -> Result<()> {
        let n = self.starts.len();
        if n >= MIN_GROUP || (lines.is_some() && n > 0) {
            self.buf.resize(self.hi - self.lo, 0);
            f.read_exact_at(&mut self.buf, base + self.lo as u64)?;
            for (i, &s) in self.starts.iter().enumerate() {
                let run = &self.buf[s - self.lo..][..self.len];
                let put = lines.map_or(self.len, |l| l.put);
                let dst = &mut out[self.at + i * put..][..put];
                match lines {
                    // SAFETY: the caller initialised `out`.
                    Some(l) => l.copy(run, unsafe { uninit::assume_init(dst) }),
                    None => uninit::copy_from(dst, run),
                }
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
