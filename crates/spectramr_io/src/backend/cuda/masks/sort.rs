//! The sort launches of `family_sort.cu`, shared by the family and the budget modules.

use crate::backend::cuda::runtime::common::{BLOCK, grid_checked, u};
use crate::backend::cuda::runtime::rt::{Arg, Launch};
use crate::core::error::Result;

/// Pairs one block sorts in shared memory (`SORT_CHUNK` in `family_sort.cu`).
const CHUNK: usize = 2048;

/// Sort each of `batch` planes of `pad` (a power of two) `(u64 key, u32 value)` pairs ascending:
/// the chunks in shared memory, then per longer stage its far steps, one launch each, and the
/// chunks again.
pub(super) fn sort(l: &Launch, (keys, vals): (u64, u64), pad: usize, batch: usize) -> Result<()> {
    let chunks = |stage: usize| {
        let mut a = [Arg::P(keys), Arg::P(vals), u(pad), u(stage)];
        l.run("fm_sort", (blocks(pad, batch), 1), BLOCK, &mut a)
    };
    let pairs = batch * pad / 2;
    chunks(0)?;
    for (stage, far) in stages(pad) {
        for j in far {
            let mut a = [
                Arg::P(keys),
                Arg::P(vals),
                u(pad),
                u(stage),
                u(j),
                Arg::L(pairs as u64),
            ];
            l.run("fm_sort_step", grid_checked(pairs)?, BLOCK, &mut a)?;
        }
        chunks(stage)?;
    }
    Ok(())
}

/// Blocks of a `fm_sort` launch: a chunk each, or a plane shorter than one.
fn blocks(pad: usize, batch: usize) -> u32 {
    (batch * pad / pad.min(CHUNK)) as u32
}

/// The stages longer than a chunk, each with the distances of its far steps.
fn stages(pad: usize) -> Vec<(usize, Vec<usize>)> {
    let doubled = |from: usize, to: usize| {
        std::iter::successors(Some(from), |s| Some(2 * s)).take_while(move |&s| s <= to)
    };
    doubled(2 * CHUNK, pad)
        .map(|stage| {
            let mut far: Vec<usize> = doubled(CHUNK, stage / 2).collect();
            far.reverse();
            (stage, far)
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The launches of `sort` replayed on the host.
    fn replay(k: &mut [(u64, u32)], pad: usize, plan: &[(usize, Vec<usize>)]) {
        let step = |k: &mut [(u64, u32)], stage: usize, j: usize| {
            for i in (0..k.len()).filter(|i| i & j == 0) {
                let up = i & (pad - 1) & stage == 0;
                if (k[i + j] < k[i]) == up {
                    k.swap(i, i + j);
                }
            }
        };
        let near = |k: &mut [(u64, u32)], stage: usize| {
            let mut j = stage.min(CHUNK) / 2;
            while j > 0 {
                step(k, stage, j);
                j /= 2;
            }
        };
        let mut stage = 2;
        while stage <= pad.min(CHUNK) {
            near(k, stage);
            stage *= 2;
        }
        for (stage, far) in plan {
            far.iter().for_each(|&j| step(k, *stage, j));
            near(k, *stage);
        }
    }

    #[test]
    fn the_launches_sort_every_plane_and_a_missing_step_does_not() {
        for pad in [1, 2, 256, CHUNK, 2 * CHUNK, 16 * CHUNK] {
            let make = || -> Vec<(u64, u32)> {
                (0..3 * pad)
                    .map(|i| ((i as u64 * 2_654_435_761) % 997, (i % pad) as u32))
                    .collect()
            };
            let mut want = make();
            want.chunks_mut(pad).for_each(|c| c.sort_unstable());
            let (mut got, mut plan) = (make(), stages(pad));
            replay(&mut got, pad, &plan);
            assert!(got == want, "pad {pad}");
            if let Some((_, far)) = plan.last_mut() {
                far.pop();
                let mut broken = make();
                replay(&mut broken, pad, &plan);
                assert!(broken != want, "pad {pad}: a dropped step went unseen");
            }
        }
    }

    #[test]
    fn a_short_plane_takes_one_block_and_a_long_one_a_block_per_chunk() {
        for (pad, batch, want) in [(256, 8, 8), (CHUNK, 3, 3), (131_072, 2, 128)] {
            assert_eq!(blocks(pad, batch), want, "pad {pad}");
        }
    }
}
