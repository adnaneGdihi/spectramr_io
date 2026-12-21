//! One data-parallel rank's share of an epoch order: the plane's only shard owner.
//!
//! Every rank computes the same order (the pass's Philox permutation, or `0..n`), and rank `r`
//! of `w` keeps positions `r, r + w, ...`, as `torch.utils.data.DistributedSampler` does. A
//! training share (`pad`) wraps the order from its head until every rank holds `ceil(n / w)`
//! items (`DistributedSampler(drop_last=False)`); an evaluation share does not pad, so each
//! item is scored once and the first `n % w` ranks hold one more (`ShardedEvalSampler`).

use super::super::core::error::{Error, Result};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Shard {
    pub rank: usize,
    pub world: usize,
    pub pad: bool,
}

impl Shard {
    /// A share; `world == 0` or `rank >= world` raises (`ValueError`).
    pub fn new(rank: i64, world: i64, pad: bool) -> Result<Self> {
        if world < 1 || rank < 0 || rank >= world {
            return Err(Error::Value(format!(
                "data-parallel rank {rank} of world size {world}: the world size must be >= 1 \
                 and the rank in [0, world)"
            )));
        }
        Ok(Shard {
            rank: rank as usize,
            world: world as usize,
            pad,
        })
    }

    /// Items this rank serves of an epoch of `n`.
    pub fn len(&self, n: usize) -> usize {
        if self.pad {
            if n == 0 { 0 } else { n.div_ceil(self.world) }
        } else {
            n.saturating_sub(self.rank).div_ceil(self.world)
        }
    }

    /// This rank's items of `order`, in order.
    pub fn select(&self, order: &[u64]) -> Vec<u64> {
        let n = order.len();
        (0..self.len(n))
            .map(|j| order[(self.rank + j * self.world) % n])
            .collect()
    }
}
