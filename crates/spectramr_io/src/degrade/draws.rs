//! Where a kernel's random numbers come from: the owner's recorded draws (parity), or
//! `rng::Stream` keyed by the call's seed.
//!
//! Native layout: a draw named by a kernel is a flat array of `per` values per sample; value `j` of
//! sample `b` is variate `b * stride + offset + j` of the stream's float32 normal or uniform kind.
//! Two draws of one kernel take disjoint `offset`s within the sample's `stride`, so a sample reads
//! only its own counters: its realisation does not depend on the batch, the chunking or the
//! thread count, and it does not depend on θ (the seed does not), so a corruption that scales a
//! draw by θ is nested in θ.
//! Kernels whose draws are a selection keep their own layout and say so: D50 the sub-streams of
//! `coils/dropout.rs`, D3 one stream permutation per call.

use super::super::core::error::{Error, Result};
use super::super::rng::Stream;
use std::sync::atomic::{AtomicBool, Ordering};

/// The owner's draws by name, each in the owner's layout; empty for native draws.
#[derive(Default)]
pub struct Draws {
    given: Vec<(String, Vec<f32>)>,
    used: Vec<AtomicBool>,
    given64: Vec<(String, Vec<f64>)>,
    used64: Vec<AtomicBool>,
}

impl Draws {
    pub fn new(given: Vec<(String, Vec<f32>)>) -> Self {
        let used = given.iter().map(|_| AtomicBool::new(false)).collect();
        Self {
            given,
            used,
            ..Self::default()
        }
    }

    /// These draws plus the owner's float64 ones (a `torch.rand(..., dtype=float64)`).
    pub fn with_f64(mut self, given64: Vec<(String, Vec<f64>)>) -> Self {
        self.used64 = given64.iter().map(|_| AtomicBool::new(false)).collect();
        self.given64 = given64;
        self
    }

    pub fn is_native(&self) -> bool {
        self.given.is_empty() && self.given64.is_empty()
    }

    /// Every given name is one the kernel declares.
    pub(crate) fn check(&self, declared: &[&str]) -> Result<()> {
        let names = self.given.iter().map(|(k, _)| k);
        match names
            .chain(self.given64.iter().map(|(k, _)| k))
            .find(|k| !declared.contains(&k.as_str()))
        {
            Some(k) => Err(Error::Value(format!(
                "unknown draw {k:?}; this op draws {declared:?}"
            ))),
            None => Ok(()),
        }
    }

    /// Every given draw was read (a draw the call never needed is a caller error).
    pub(crate) fn check_used(&self) -> Result<()> {
        let names = self.given.iter().map(|(k, _)| k).zip(&self.used);
        match names
            .chain(self.given64.iter().map(|(k, _)| k).zip(&self.used64))
            .find(|(_, u)| !u.load(Ordering::Relaxed))
        {
            Some((k, _)) => Err(Error::Value(format!("draw {k:?} was given but not used"))),
            None => Ok(()),
        }
    }

    /// The given names, float32 then float64.
    pub(crate) fn names(&self) -> impl Iterator<Item = &str> {
        let a = self.given.iter().map(|(k, _)| k.as_str());
        a.chain(self.given64.iter().map(|(k, _)| k.as_str()))
    }

    /// The draws named `<scope>.<name>` as a set named `<name>`, marked used here.
    pub(crate) fn scoped(&self, scope: &str) -> Draws {
        fn pick<T: Clone>(
            scope: &str,
            given: &[(String, Vec<T>)],
            used: &[AtomicBool],
        ) -> Vec<(String, Vec<T>)> {
            let mut out = Vec::new();
            for ((k, v), u) in given.iter().zip(used) {
                if let Some(name) = k.strip_prefix(scope).and_then(|r| r.strip_prefix('.')) {
                    u.store(true, Ordering::Relaxed);
                    out.push((name.to_owned(), v.clone()));
                }
            }
            out
        }
        Draws::new(pick(scope, &self.given, &self.used)).with_f64(pick(
            scope,
            &self.given64,
            &self.used64,
        ))
    }

    pub(crate) fn take(&self, name: &str) -> Option<&[f32]> {
        let i = self.given.iter().position(|(k, _)| k == name)?;
        self.used[i].store(true, Ordering::Relaxed);
        Some(&self.given[i].1)
    }
}

/// A native draw with no stream: [`super::Ctx::stream`]'s error.
pub(crate) fn outside_scope() -> Error {
    Error::Value(
        "a random draw outside a draw scope: the call has no seed, so there is no stream to \
         draw from (inject the draws or give a seed)"
            .into(),
    )
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Kind {
    Normal,
    Uniform,
}

/// One named draw of `samples * per` values.
pub struct Src<'a> {
    given: Option<&'a [f32]>,
    stream: Option<Stream>,
    kind: Kind,
    per: usize,
    stride: u64,
    offset: u64,
}

impl<'a> super::Ctx<'a> {
    /// `name`'s draws: `per` values per sample, samples contiguous.
    pub(crate) fn draw(
        &self,
        name: &str,
        kind: Kind,
        samples: usize,
        per: usize,
    ) -> Result<Src<'a>> {
        Src::new(self.draws, self.stream, name, kind, samples, per, per, 0)
    }

    /// [`Self::draw`] with sample `s` at stream position `offset + s stride`.
    pub(crate) fn draw_at(
        &self,
        name: &str,
        kind: Kind,
        samples: usize,
        per: usize,
        stride: usize,
        offset: usize,
    ) -> Result<Src<'a>> {
        Src::new(
            self.draws,
            self.stream,
            name,
            kind,
            samples,
            per,
            stride,
            offset,
        )
    }
}

impl<'a> Src<'a> {
    /// `name`'s values: the injected array (its length checked), else the stream laid out as the
    /// module doc says.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        draws: &'a Draws,
        stream: Option<Stream>,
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
            let need = samples.checked_mul(per);
            if need != Some(g.len()) {
                return Err(Error::Value(format!(
                    "draw {name:?} has {} values, the call needs {}",
                    g.len(),
                    need.map_or_else(|| format!("{samples} x {per}"), |n| n.to_string())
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

    /// A native draw's stream, kind and layout `(stride, offset)`, for a device that generates
    /// the same counters itself; `None` for injected draws.
    pub(crate) fn counters(&self) -> Option<(Stream, Kind, u64, u64)> {
        match (self.given, self.stream) {
            (None, Some(s)) => Some((s, self.kind, self.stride, self.offset)),
            _ => None,
        }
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
            let stream = self.stream.ok_or_else(outside_scope)?;
            match self.kind {
                Kind::Normal => stream.fill_normal_f32(at, dst)?,
                Kind::Uniform => stream.fill_uniform_f32(at, dst)?,
            }
            done += take;
        }
        Ok(())
    }

    /// The values of samples `0..samples`, sample-major.
    pub(crate) fn all(&self, samples: usize) -> Result<Vec<f32>> {
        let mut v = vec![0f32; samples * self.per];
        self.fill(0, &mut v)?;
        Ok(v)
    }

    /// The `per` values of sample `b`.
    pub fn sample(&self, b: usize) -> Result<Vec<f32>> {
        let mut v = vec![0f32; self.per];
        self.fill(b * self.per, &mut v)?;
        Ok(v)
    }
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

/// One call-level float64 uniform `name`: the injected value, else variate `index` of the
/// stream's f64 uniform kind (its own counter domain, so it never meets the float32 draws).
pub fn call_uniform_f64(
    draws: &Draws,
    stream: Option<Stream>,
    name: &str,
    index: u64,
) -> Result<f64> {
    if draws.is_native() {
        let mut v = [0f64];
        stream
            .ok_or_else(outside_scope)?
            .fill_uniform_f64(index, &mut v)?;
        return Ok(v[0]);
    }
    let i = draws
        .given64
        .iter()
        .position(|(k, _)| k == name)
        .ok_or_else(|| Error::Value(format!("draws were given without the float64 {name:?}")))?;
    draws.used64[i].store(true, Ordering::Relaxed);
    match draws.given64[i].1.as_slice() {
        [v] => Ok(*v),
        g => Err(Error::Value(format!(
            "draw {name:?} has {} values, the call needs 1",
            g.len()
        ))),
    }
}
