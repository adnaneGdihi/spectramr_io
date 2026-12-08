//! The draw scope: where a sample's draws come from and the seeds it hands out. Stages and
//! sources both draw under it, so it lives in the random-stream floor, below either.

use super::super::core::error::{Error, Result};
use super::{DrawId, Item, Stream};

/// Where a sample's draws come from: a root seed (decimal, any size), the pass and the sample.
#[derive(Clone, Debug)]
pub struct DrawKey {
    pub root: String,
    pub pass: i64,
    pub sample: String,
}

/// Why no draw is possible: no scope is open, or the scope gives no seed and no plan exists.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Missing {
    Scope,
    Root,
}

/// A draw key and the index of its next draw (`draws.stream_seed`, with its two refusals).
#[derive(Clone, Debug)]
pub struct DrawScope {
    pub key: std::result::Result<DrawKey, Missing>,
    /// The subject's draw counter: the index of its next draw.
    pub draws: u64,
}

impl DrawScope {
    pub fn new(key: std::result::Result<DrawKey, Missing>, draws: u64) -> Self {
        DrawScope { key, draws }
    }

    /// The seed of the next draw of `op` (`draws.stream_seed`, with its two refusals).
    pub fn seed(&mut self, op: &str) -> Result<u64> {
        self.open(op)?;
        let k = self.draws;
        self.draws += 1;
        self.seed_of(op, &k.to_string())
    }

    /// The stream of `op`'s draw `tag` fixed for the run (the root alone: every sample, pass and
    /// worker reads the same), for a parameter the owner draws once per instance.
    pub fn run_stream(&self, op: &str, tag: &str) -> Result<Stream> {
        self.open(op)?;
        let root = &self.key_of(op)?.root;
        DrawId::PerRun { op, tag }.stream(Item::Dec(root))
    }

    pub fn open(&self, op: &str) -> Result<()> {
        if matches!(self.key, Err(Missing::Scope)) {
            return Err(Error::Runtime(format!(
                "{op} draws random parameters and no spectramr.data.plane.draw_scope is active; \
                 the plane never draws from an unseeded or global generator. Open \
                 draw_scope(sample, pass_index=..., seed=...) around the call (the loader opens \
                 one per sample)."
            )));
        }
        Ok(())
    }

    fn key_of(&self, op: &str) -> Result<&DrawKey> {
        self.key.as_ref().map_err(|_| {
            Error::Runtime(format!(
                "{op} draws random parameters, the draw scope gives no seed and no SeedPlan is \
                 installed (seed_and_check_health installs one per run)"
            ))
        })
    }

    /// The seed of draw `k` of `op` in this key's scope (`k` is the subject's counter, or
    /// `s<n>` for the scope's own `n`-th draw when there is no subject).
    pub fn seed_of(&self, op: &str, k: &str) -> Result<u64> {
        let key = self.key_of(op)?;
        let (pass, sample) = (key.pass, key.sample.as_str());
        DrawId::PerDraw {
            pass,
            sample,
            op,
            k,
        }
        .seed(Item::Dec(&key.root))
    }

    pub fn stream(&mut self, op: &str) -> Result<Stream> {
        Ok(Stream::from_seed(self.seed(op)?))
    }

    /// The stream of draw `k` of `op`, which leaves the subject's counter alone.
    pub fn stream_at(&self, op: &str, k: &str) -> Result<Stream> {
        Ok(Stream::from_seed(self.seed_of(op, k)?))
    }

    /// `n` uniforms in `[low, high)` from one stream (`draws.uniform`).
    pub fn uniform(&mut self, op: &str, n: usize, low: f64, high: f64) -> Result<Vec<f64>> {
        let mut out = vec![0.0; n];
        self.stream(op)?.fill_uniform_f64(0, &mut out)?;
        Ok(out.into_iter().map(|u| low + (high - low) * u).collect())
    }

    /// `n` integers uniform in `[0, bound)` from one stream (`draws.below`).
    pub fn below(&mut self, op: &str, bound: u64, n: usize) -> Result<Vec<u64>> {
        let mut out = vec![0; n];
        self.stream(op)?.fill_below(bound, 0, &mut out)?;
        Ok(out)
    }

    /// One index drawn with probability proportional to `weights` (`draws.choose`).
    pub fn choose(&mut self, op: &str, weights: &[f64]) -> Result<usize> {
        let mut out = [0u64; 1];
        self.stream(op)?
            .sample_weighted_into(0, weights, &mut out)?;
        Ok(out[0] as usize)
    }
}
