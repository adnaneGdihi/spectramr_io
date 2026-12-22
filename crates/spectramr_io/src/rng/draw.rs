//! Draws that consume a variable number of words. Draw `i` of such a kind reads its own sub-stream,
//! the `u64`s of blocks `[i_lo, i_hi, domain, j]` for `j = 0, 1, ...` (two per block, high word
//! first), so it is still a pure function of (key, kind, i) whatever the batching.
//!
//! - `below(n)`: Lemire's multiply-and-reject on 64 bits, no modulo bias.
//! - `permutation`: Fisher–Yates from the last position down, `j = below(t + 1)`.
//! - `sample_weighted`: k of n without replacement, with probability proportional to weight among
//!   the items not yet taken (what `torch.multinomial(replacement=False)` and
//!   `numpy.random.choice(p=, replace=False)` sample). Exponential race (Efraimidis–Spirakis):
//!   item `m` gets `e_m = -ln(u_m) / w_m` with `u_m` the `m`-th `u64` of the sub-stream mapped to
//!   `(0, 1]`; the k smallest `e_m`, ascending (ties by index), are the sample in draw order.
//!   Zero-weight items are never taken. Scratch: `16 * (#positive weights)` bytes per call.
//! - `sample_cdf`: one position of a cumulative weight table (inverse-transform sampling, as
//!   torchio's `WeightedSampler`): the first entry reaching `max(2^-23, u) * total`. One `u64`
//!   per draw, no scratch, so a table built once serves every draw.

use super::super::core::error::{Error, Result};
use super::normal64::ln;
use super::stream::{Stream, end_of, pair, unit53, unit53_open0};

pub(super) const D_BELOW: u32 = 6;
pub(super) const D_PERM: u32 = 7;
pub(super) const D_WEIGHTED: u32 = 8;
// Shares 9 with `stream::D_NORMAL_F32`: renumbering moves published draws, so no stream may draw
// both (`tests_domains.rs`).
pub(super) const D_CDF: u32 = 9;

/// The `u64` sequence of one draw's sub-stream.
pub struct Sub {
    stream: Stream,
    domain: u32,
    index: u64,
    j: u32,
    words: [u32; 4],
    lane: usize,
}

impl Sub {
    pub fn new(stream: Stream, domain: u32, index: u64) -> Self {
        Self {
            stream,
            domain,
            index,
            j: 0,
            words: [0; 4],
            lane: 2,
        }
    }

    pub fn next_u64(&mut self) -> u64 {
        if self.lane == 2 {
            self.words = self.stream.block(self.domain, self.index, self.j);
            self.j = self.j.wrapping_add(1);
            self.lane = 0;
        }
        self.lane += 1;
        pair(&self.words, self.lane - 1)
    }

    /// Uniform in `[0, n)`; `n >= 1`.
    pub fn below(&mut self, n: u64) -> u64 {
        let threshold = n.wrapping_neg() % n;
        loop {
            let m = u128::from(self.next_u64()) * u128::from(n);
            if (m as u64) >= threshold {
                return (m >> 64) as u64;
            }
        }
    }
}

/// The key of an item with weight `w > 0` whose sub-stream word is `x`: `-ln(u) / w`, `u` in
/// `(0, 1]`. The log is the crate's own (`normal64::ln`), which `runtime/rng.cu` repeats.
#[inline]
pub fn weighted_key(x: u64, w: f64) -> f64 {
    -ln(unit53_open0(x)) / w
}

impl Stream {
    /// `out[k]` uniform in `[0, n)`, draw `start + k`.
    pub fn fill_below(&self, n: u64, start: u64, out: &mut [u64]) -> Result<()> {
        if n == 0 {
            return Err(Error::Value("below(n) needs n >= 1".into()));
        }
        end_of(start, out.len())?;
        for (k, o) in out.iter_mut().enumerate() {
            *o = Sub::new(*self, D_BELOW, start + k as u64).below(n);
        }
        Ok(())
    }

    /// Permutation number `index` of `0..n` as `i64`.
    pub fn permutation_i64(&self, index: u64, n: usize) -> Result<Vec<i64>> {
        let mut p = vec![0u64; n];
        self.permutation_into(index, &mut p)?;
        Ok(p.into_iter().map(|v| v as i64).collect())
    }

    /// Permutation number `index` of `0..out.len()`, written into `out`.
    pub fn permutation_into(&self, index: u64, out: &mut [u64]) -> Result<()> {
        if u32::try_from(out.len()).is_err() {
            return Err(Error::Value(format!(
                "permutation of {} items exceeds 2^32",
                out.len()
            )));
        }
        for (t, o) in out.iter_mut().enumerate() {
            *o = t as u64;
        }
        let mut sub = Sub::new(*self, D_PERM, index);
        for t in (1..out.len()).rev() {
            let j = sub.below(t as u64 + 1) as usize;
            out.swap(t, j);
        }
        Ok(())
    }

    /// The keys of sample number `index` for every item, `+inf` for a zero weight (never taken).
    pub fn weighted_keys_into(&self, index: u64, weights: &[f64], out: &mut [f64]) -> Result<()> {
        if out.len() != weights.len() {
            return Err(Error::Value("one key per weight".into()));
        }
        let mut sub = Sub::new(*self, D_WEIGHTED, index);
        for (o, &w) in out.iter_mut().zip(weights) {
            let x = sub.next_u64();
            *o = if w > 0.0 {
                weighted_key(x, w)
            } else {
                f64::INFINITY
            };
        }
        Ok(())
    }

    /// Sample number `index`: `out.len()` distinct indices of `weights`, in draw order.
    pub fn sample_weighted_into(&self, index: u64, weights: &[f64], out: &mut [u64]) -> Result<()> {
        if let Some(m) = weights.iter().position(|w| !(w.is_finite() && *w >= 0.0)) {
            return Err(Error::Value(format!(
                "weight {m} is {}: weights must be finite and >= 0",
                weights[m]
            )));
        }
        let k = out.len();
        let mut sub = Sub::new(*self, D_WEIGHTED, index);
        let mut keys: Vec<(f64, u64)> = Vec::with_capacity(weights.len());
        for (m, &w) in weights.iter().enumerate() {
            let x = sub.next_u64();
            if w > 0.0 {
                keys.push((weighted_key(x, w), m as u64));
            }
        }
        if k > keys.len() {
            return Err(Error::Value(format!(
                "cannot take {k} items without replacement: {} have positive weight",
                keys.len()
            )));
        }
        if k == 0 {
            return Ok(());
        }
        let order = |a: &(f64, u64), b: &(f64, u64)| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1));
        keys.select_nth_unstable_by(k - 1, order);
        keys[..k].sort_unstable_by(order);
        for (o, &(_, m)) in out.iter_mut().zip(&keys[..k]) {
            *o = m;
        }
        Ok(())
    }
}

impl Stream {
    /// Draw number `index` over the non-decreasing cumulative weights `cdf`: the first position
    /// whose cumulative weight reaches `max(2^-23, u) * cdf[last]`, so a zero-weight position is
    /// never returned. The floor is torchio's (`float32` eps), which keeps `u = 0` off position 0.
    pub fn sample_cdf(&self, index: u64, cdf: &[f64]) -> Result<usize> {
        let total = match cdf.last() {
            Some(&t) if t > 0.0 && t.is_finite() => t,
            _ => {
                return Err(Error::Value(format!(
                    "a cumulative weight table must end in a positive finite total, got {:?}",
                    cdf.last()
                )));
            }
        };
        let u = unit53(Sub::new(*self, D_CDF, index).next_u64());
        let r = u.max(f64::from(f32::EPSILON)) * total;
        Ok(cdf.partition_point(|&c| c < r).min(cdf.len() - 1))
    }
}
