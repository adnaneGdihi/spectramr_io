//! Which loaded repetition an M4Raw item serves as its input under `input_repetition: random`
//! (`m4raw_input_repetition.py`, `m4raw_pair_draw.py`), and the `rep_pair` target drawn with it.
//!
//! Every draw is keyed on (root, pass, item): the active draw scope's pass, the item index (the
//! owner's `group_index`), and as root the declared `pair_seed` under `rep_pair` and
//! `same_repetition` (the owner's key) or the scope's root under `phase_aligned_mean` (the owner
//! draws there from an unkeyed per-process NumPy stream; the plane replaces it, owner ruling of
//! 2026-11-29). The stream is `StageCtx`'s (`derive_seed(root, "data_sample", ["plane|<pass>|
//! <item>|<op>|0"])`, Philox), so the draws are distribution-only against the owner's: uniform
//! over the `n` loaded repetitions, or over the `n(n-1)` ordered pairs `(k, j != k)` numbered as
//! `ordered_pair_from_code`. Fewer than two loaded repetitions serve repetition 0 undrawn.

use super::super::core::error::{Error, Result};
use super::super::transforms::stage::{DrawKey, StageCtx};
use super::family::Key;
use super::m4raw_target::TargetMode;
use super::options::Options as Opts;

/// The input draw of an M4Raw family: none (`first`), or random with the `pair_seed` root.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum InputDraw {
    First,
    Random { pair_seed: Option<i64> },
}

impl InputDraw {
    /// `input_repetition` is recorded only when random (absent: `first`, so earlier indexes keep
    /// their bytes); `pair_seed` is then required, an int exactly where the owner reads it.
    pub fn parse(o: &Opts<'_>, target: TargetMode) -> Result<Self> {
        if !o.given("input_repetition") {
            return Ok(InputDraw::First);
        }
        match o.text("input_repetition")? {
            "random" => {
                if target.is_split() {
                    return Err(Error::Value(format!(
                        "[M4Raw] input_repetition='random' is not read under target_mode={target:?}"
                    )));
                }
                if target == TargetMode::ComplexMean {
                    return Err(Error::Value(
                        "[M4Raw] input_repetition='random' is not read under \
                         target_mode='complex_mean'"
                            .into(),
                    ));
                }
                let pair_seed = o.maybe_int("pair_seed")?;
                let keyed = matches!(target, TargetMode::RepPair | TargetMode::SameRepetition);
                if keyed != pair_seed.is_some() || pair_seed.is_some_and(|s| s < 0) {
                    return Err(Error::Value(format!(
                        "[M4Raw] input_repetition='random' under target_mode={target:?}: \
                         pair_seed={pair_seed:?}; a seed >= 0 exactly under rep_pair and \
                         same_repetition, None otherwise"
                    )));
                }
                Ok(InputDraw::Random { pair_seed })
            }
            m => Err(Error::Value(format!(
                "M4Raw option input_repetition={m:?}: recorded only as 'random'"
            ))),
        }
    }
}

pub const OP_INPUT: &str = "m4raw.input_repetition";
pub const OP_PAIR: &str = "m4raw.repetition_pair";

/// The ordered pair numbered `u` in `[0, n(n-1))` (`ordered_pair_from_code`).
pub fn ordered_pair(n: usize, u: usize) -> (usize, usize) {
    let (k, r) = (u / (n - 1), u % (n - 1));
    (k, r + usize::from(r >= k))
}

/// The seed of item `idx`'s draw `op`: `key`'s pass, the item as the sample, `root` if given.
pub fn seed(key: &Key, root: Option<i64>, idx: usize, op: &str) -> Result<u64> {
    let keyed = key.clone().map(|k| DrawKey {
        root: root.map_or(k.root, |r| r.to_string()),
        pass: k.pass,
        sample: idx.to_string(),
    });
    StageCtx::new(keyed, 0, 1).seed(op)
}

/// The ordered pair of `n` items drawn uniformly for item `i` under `op`.
pub fn drawn_pair(key: &Key, i: usize, op: &str, n: usize) -> Result<(usize, usize)> {
    let mut u = [0u64; 1];
    super::super::rng::Stream::from_seed(seed(key, None, i, op)?).fill_below(
        (n * (n - 1)) as u64,
        0,
        &mut u,
    )?;
    Ok(ordered_pair(n, u[0] as usize))
}

/// `(input, target)` positions among the `n` loaded repetitions; the target only under `rep_pair`.
pub fn draw(
    d: InputDraw,
    target: TargetMode,
    key: &Key,
    idx: usize,
    n: usize,
) -> Result<(usize, Option<usize>)> {
    let InputDraw::Random { pair_seed } = d else {
        return Ok((0, None));
    };
    if n < 2 {
        return Ok((0, None));
    }
    let below = |op: &str, root: Option<i64>, bound: usize| -> Result<usize> {
        let mut out = [0u64; 1];
        super::super::rng::Stream::from_seed(seed(key, root, idx, op)?).fill_below(
            bound as u64,
            0,
            &mut out,
        )?;
        Ok(out[0] as usize)
    };
    // `parse` proved the state: a seed exactly under the keyed modes, never `complex_mean`.
    match (target, pair_seed) {
        (TargetMode::RepPair, root @ Some(_)) => {
            let (k, j) = ordered_pair(n, below(OP_PAIR, root, n * (n - 1))?);
            Ok((k, Some(j)))
        }
        (TargetMode::SameRepetition, root @ Some(_)) => Ok((below(OP_INPUT, root, n)?, None)),
        (TargetMode::PhaseAlignedMean, None) => Ok((below(OP_INPUT, None, n)?, None)),
        (t, s) => Err(Error::Runtime(format!(
            "[M4Raw] InputDraw::Random {{ pair_seed: {s:?} }} under target_mode={t:?} was not \
             made by InputDraw::parse"
        ))),
    }
}

/// Where original repetition `j` sits once the input `k` is moved to the front.
pub fn position(j: usize, k: usize) -> usize {
    match j.cmp(&k) {
        std::cmp::Ordering::Equal => 0,
        std::cmp::Ordering::Less => j + 1,
        std::cmp::Ordering::Greater => j,
    }
}

#[cfg(test)]
mod tests {
    use super::{ordered_pair, position};

    #[test]
    fn ordered_pairs_number_every_pair_once() {
        for n in 2..7 {
            let mut seen = std::collections::HashSet::new();
            for u in 0..n * (n - 1) {
                let (k, j) = ordered_pair(n, u);
                assert!(k != j && k < n && j < n);
                assert!(seen.insert((k, j)));
            }
        }
    }

    #[test]
    fn position_is_where_the_reorder_puts_a_repetition() {
        for n in 1..7 {
            for k in 0..n {
                let order: Vec<usize> = std::iter::once(k)
                    .chain((0..n).filter(|&j| j != k))
                    .collect();
                for (at, &j) in order.iter().enumerate() {
                    assert_eq!(position(j, k), at);
                }
            }
        }
    }
}
