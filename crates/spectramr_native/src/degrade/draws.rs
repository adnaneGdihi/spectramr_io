//! Where a kernel's random numbers come from: the owner's recorded draws (parity), or
//! `rng::Stream` keyed by the call's seed.
//!
//! Native layout: a draw named by a kernel is a flat array of `per` values per sample; value `j` of
//! sample `b` is variate `b * stride + offset + j` of the stream's float32 normal or uniform kind.
//! Two draws of one kernel take disjoint `offset`s within the sample's `stride`, so a sample reads
//! only its own counters: its realisation does not depend on the batch, the chunking or the
//! thread count, and it does not depend on θ (the seed does not), so a corruption that scales a
//! draw by θ is nested in θ.

use super::super::core::error::{Error, Result};
use super::super::core::scoped_par;
use super::super::rng::Stream;
use std::sync::atomic::{AtomicBool, Ordering};

/// Elements per piece of a parallel loop (64 KiB of complex64).
pub const CHUNK: usize = 8192;

/// The owner's draws by name, each in the owner's layout; empty for native draws.
#[derive(Default)]
pub struct Draws {
    given: Vec<(String, Vec<f32>)>,
    used: Vec<AtomicBool>,
}

impl Draws {
    pub fn new(given: Vec<(String, Vec<f32>)>) -> Self {
        let used = given.iter().map(|_| AtomicBool::new(false)).collect();
        Self { given, used }
    }

    pub fn is_native(&self) -> bool {
        self.given.is_empty()
    }

    /// Every given name is one the kernel declares.
    pub(super) fn check(&self, declared: &[&str]) -> Result<()> {
        match self
            .given
            .iter()
            .find(|(k, _)| !declared.contains(&k.as_str()))
        {
            Some((k, _)) => Err(Error::Value(format!(
                "unknown draw {k:?}; this op draws {declared:?}"
            ))),
            None => Ok(()),
        }
    }

    /// Every given draw was read (a draw the call never needed is a caller error).
    pub(super) fn check_used(&self) -> Result<()> {
        match self
            .given
            .iter()
            .zip(&self.used)
            .find(|(_, u)| !u.load(Ordering::Relaxed))
        {
            Some(((k, _), _)) => Err(Error::Value(format!("draw {k:?} was given but not used"))),
            None => Ok(()),
        }
    }

    fn take(&self, name: &str) -> Option<&[f32]> {
        let i = self.given.iter().position(|(k, _)| k == name)?;
        self.used[i].store(true, Ordering::Relaxed);
        Some(&self.given[i].1)
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Kind {
    Normal,
    Uniform,
}

/// One named draw of `samples * per` values.
pub struct Src<'a> {
    given: Option<&'a [f32]>,
    stream: Stream,
    kind: Kind,
    per: usize,
    stride: u64,
    offset: u64,
}

impl<'a> Src<'a> {
    /// `name`'s values: the injected array (its length checked), else the stream laid out as the
    /// module doc says.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        draws: &'a Draws,
        stream: Stream,
        name: &str,
        kind: Kind,
        samples: usize,
        per: usize,
        stride: usize,
        offset: usize,
    ) -> Result<Self> {
        let given = if draws.is_native() {
            None
        } else {
            let g = draws
                .take(name)
                .ok_or_else(|| Error::Value(format!("draws were given without {name:?}")))?;
            if g.len() != samples * per {
                return Err(Error::Value(format!(
                    "draw {name:?} has {} values, the call needs {}",
                    g.len(),
                    samples * per
                )));
            }
            Some(g)
        };
        Ok(Self {
            given,
            stream,
            kind,
            per,
            stride: stride as u64,
            offset: offset as u64,
        })
    }

    pub fn is_given(&self) -> bool {
        self.given.is_some()
    }

    /// Values `[start, start + out.len())` of the flat draw.
    pub fn fill(&self, start: usize, out: &mut [f32]) -> Result<()> {
        if let Some(g) = self.given {
            out.copy_from_slice(&g[start..start + out.len()]);
            return Ok(());
        }
        let mut done = 0;
        while done < out.len() {
            let i = start + done;
            let (b, j) = (i / self.per, i % self.per);
            let take = (self.per - j).min(out.len() - done);
            let at = (b as u64)
                .checked_mul(self.stride)
                .and_then(|v| v.checked_add(self.offset + j as u64))
                .ok_or_else(|| Error::Value("draw index overflows the counter".into()))?;
            let dst = &mut out[done..done + take];
            match self.kind {
                Kind::Normal => self.stream.fill_normal_f32(at, dst)?,
                Kind::Uniform => self.stream.fill_uniform_f32(at, dst)?,
            }
            done += take;
        }
        Ok(())
    }

    /// The `per` values of sample `b`.
    pub fn sample(&self, b: usize) -> Result<Vec<f32>> {
        let mut v = vec![0f32; self.per];
        self.fill(b * self.per, &mut v)?;
        Ok(v)
    }
}

/// `f(start, piece)` over `buf` cut into `CHUNK` pieces, the pieces split across `threads`; a
/// piece's work must depend only on `start`, so the result does not depend on the thread count.
pub fn for_chunks<T: Send>(
    buf: &mut [T],
    threads: usize,
    f: impl Fn(usize, &mut [T]) -> Result<()> + Sync,
) -> Result<()> {
    scoped_par::try_for_each_run(buf, CHUNK, threads, |first, run| {
        for (k, piece) in run.chunks_mut(CHUNK).enumerate() {
            f((first + k) * CHUNK, piece)?;
        }
        Ok(())
    })
}

/// `(sample, offset in piece, len)` for each run of one sample in `[start, start + len)`.
pub fn segments(
    start: usize,
    len: usize,
    per: usize,
) -> impl Iterator<Item = (usize, usize, usize)> {
    let mut at = 0;
    std::iter::from_fn(move || {
        (at < len).then(|| {
            let i = start + at;
            let take = (per - i % per).min(len - at);
            let seg = (i / per, at, take);
            at += take;
            seg
        })
    })
}
