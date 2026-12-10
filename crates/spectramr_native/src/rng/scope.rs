//! The draw scope: where a sample's draws come from and the seeds it hands out. Stages and
//! sources both draw under it, so it lives in the random-stream floor, below either.

use super::super::core::error::Result;
use super::super::core::meta::Meta;
use super::super::core::refusal::Refusal;
use super::replay::{Replay, Replayed, wrong_type};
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
    /// Values injected for this call's draws (empty unless the caller injects).
    pub replay: Replay,
}

impl DrawScope {
    pub fn new(key: std::result::Result<DrawKey, Missing>, draws: u64) -> Self {
        DrawScope {
            key,
            draws,
            replay: Replay::default(),
        }
    }

    pub fn with_replay(mut self, replay: Replay) -> Self {
        self.replay = replay;
        self
    }

    /// The value injected for draw `role` of `op`, standing for the draw `seed(op)` would take:
    /// the counter advances by one when it is found, so both branches leave it in the same place.
    /// Asking again for a consumed value is refused, never answered with `None`.
    pub fn replayed(&mut self, op: &str, role: &str) -> Result<Option<&Meta>> {
        let Some(value) = self.replay.take(op, role)? else {
            return Ok(None);
        };
        self.draws += 1;
        Ok(Some(value))
    }

    /// The injected value of `(op, role)` read as `T`, standing for `draws` counter draws of the
    /// fresh path (one per image for a per-image draw, none for a draw keyed off the counter), so
    /// the counter ends where the fresh call leaves it. A value `T` cannot hold is refused by name.
    pub fn replayed_as<T: Replayed>(
        &mut self,
        op: &str,
        role: &str,
        draws: u64,
    ) -> Result<Option<T>> {
        let Some(m) = self.replay.take(op, role)? else {
            return Ok(None);
        };
        let v = T::read(m).ok_or_else(|| wrong_type::<T>(op, role))?;
        self.draws += draws;
        Ok(Some(v))
    }

    /// The end of the call: refuses the injected values nobody consumed.
    pub fn finish(&self) -> Result<()> {
        Ok(self.replay.check_consumed()?)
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

    /// The stream of `op`'s draw `tag` for one `instance`, fixed for the run: a parameter the
    /// owner draws once per constructed instance.
    pub fn instance_stream(&self, op: &str, tag: &str, instance: &str) -> Result<Stream> {
        self.open(op)?;
        let root = &self.key_of(op)?.root;
        DrawId::PerInstance { op, tag, instance }.stream(Item::Dec(root))
    }

    pub fn open(&self, op: &str) -> Result<()> {
        if matches!(self.key, Err(Missing::Scope)) {
            return Err(Refusal::NoScope { op: op.to_owned() }.into());
        }
        Ok(())
    }

    fn key_of(&self, op: &str) -> Result<&DrawKey> {
        self.key
            .as_ref()
            .map_err(|_| Refusal::NoSeed { op: op.to_owned() }.into())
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

    /// The stream of the scope's own draw `n` of `op` (`s<n>`, a draw with no subject counter),
    /// which leaves the counter alone.
    pub fn scope_stream_at(&self, op: &str, n: u64) -> Result<Stream> {
        self.stream_at(op, &format!("s{n}"))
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
