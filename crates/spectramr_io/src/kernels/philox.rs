//! Philox4x32-10 (Salmon et al., SC'11, "Parallel random numbers: as easy as 1, 2, 3"), the
//! counter-based generator behind cuRAND and Random123. A stream is a pure function of
//! (key, counter), so each sample draws the same numbers whatever thread runs it.

const M0: u32 = 0xD251_1F53;
const M1: u32 = 0xCD9E_8D57;
const W0: u32 = 0x9E37_79B9;
const W1: u32 = 0xBB67_AE85;

#[inline(always)]
fn mulhilo(a: u32, b: u32) -> (u32, u32) {
    let p = u64::from(a) * u64::from(b);
    ((p >> 32) as u32, p as u32)
}

/// Ten rounds of the Philox4x32 bijection of `ctr` under `key`. Always inlined, so the batch
/// loops of `rng::normal` vectorise over blocks instead of calling one block at a time.
#[inline(always)]
pub fn philox4x32_10(mut ctr: [u32; 4], mut key: [u32; 2]) -> [u32; 4] {
    for round in 0..10 {
        if round > 0 {
            key = [key[0].wrapping_add(W0), key[1].wrapping_add(W1)];
        }
        let (hi0, lo0) = mulhilo(M0, ctr[0]);
        let (hi1, lo1) = mulhilo(M1, ctr[2]);
        ctr = [hi1 ^ ctr[1] ^ key[0], lo1, hi0 ^ ctr[3] ^ key[1], lo0];
    }
    ctr
}

/// Sequential stream: key = seed, counter = (block, stream, index_lo, index_hi), 32-bit Lemire
/// `below`. Deliberately not `rng::Stream` (random access, `[block_lo, block_hi, domain, sub]`,
/// 64-bit `below`): the Poisson masks are pinned to it by
/// `tests/goldens/masks_outside_digest.json`.
pub struct SeqPhilox {
    key: [u32; 2],
    stream: u32,
    index: u64,
    block: u32,
    buf: [u32; 4],
    used: usize,
}

impl SeqPhilox {
    pub fn new(seed: u64, stream: u32, index: u64) -> Self {
        Self {
            key: [seed as u32, (seed >> 32) as u32],
            stream,
            index,
            block: 0,
            buf: [0; 4],
            used: 4,
        }
    }

    pub fn next_u32(&mut self) -> u32 {
        if self.used == 4 {
            let ctr = [
                self.block,
                self.stream,
                self.index as u32,
                (self.index >> 32) as u32,
            ];
            self.buf = philox4x32_10(ctr, self.key);
            self.block = self.block.wrapping_add(1);
            self.used = 0;
        }
        self.used += 1;
        self.buf[self.used - 1]
    }

    /// Uniform integer in `[0, n)`, unbiased (Lemire's multiply-and-reject); `n` must be >= 1.
    pub fn below(&mut self, n: u32) -> u32 {
        let threshold = n.wrapping_neg() % n;
        loop {
            let m = u64::from(self.next_u32()) * u64::from(n);
            if (m as u32) >= threshold {
                return (m >> 32) as u32;
            }
        }
    }

    /// In-place uniform shuffle (Fisher-Yates).
    pub fn shuffle(&mut self, v: &mut [u32]) {
        for i in (1..v.len()).rev() {
            let j = self.below(i as u32 + 1) as usize;
            v.swap(i, j);
        }
    }

    /// Move a uniform `k`-subset to the front of `v` (partial Fisher-Yates); `k <= v.len()`.
    pub fn choose_front(&mut self, v: &mut [u32], k: usize) {
        let n = v.len();
        for i in 0..k {
            let j = i + self.below((n - i) as u32) as usize;
            v.swap(i, j);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // Known-answer vectors from Random123 kat_vectors (philox4x32 10 rounds).
    #[test]
    fn matches_random123_known_answers() {
        assert_eq!(
            philox4x32_10([0; 4], [0; 2]),
            [0x6627_e8d5, 0xe169_c58d, 0xbc57_ac4c, 0x9b00_dbd8]
        );
        assert_eq!(
            philox4x32_10([u32::MAX; 4], [u32::MAX; 2]),
            [0x408f_276d, 0x41c8_3b0e, 0xa20b_c7c6, 0x6d54_51fd]
        );
        assert_eq!(
            philox4x32_10(
                [0x243f_6a88, 0x85a3_08d3, 0x1319_8a2e, 0x0370_7344],
                [0xa409_3822, 0x299f_31d0]
            ),
            [0xd16c_fe09, 0x94fd_cceb, 0x5001_e420, 0x2412_6ea1]
        );
    }

    #[test]
    fn bounded_draws_cover_the_range_uniformly() {
        let mut g = SeqPhilox::new(7, 0, 0);
        let mut hist = [0u32; 6];
        for _ in 0..60_000 {
            hist[g.below(6) as usize] += 1;
        }
        // Each bin expects 10_000 with sd ~91; 5 sd is a loose but meaningful bound.
        assert!(hist.iter().all(|&c| c.abs_diff(10_000) < 460), "{hist:?}");
    }

    #[test]
    fn streams_with_different_index_or_seed_differ() {
        let draw = |seed, index| {
            let mut g = SeqPhilox::new(seed, 0, index);
            (0..8).map(|_| g.next_u32()).collect::<Vec<u32>>()
        };
        assert_ne!(draw(1, 0), draw(1, 1));
        assert_ne!(draw(1, 0), draw(2, 0));
        assert_eq!(draw(1, 0), draw(1, 0));
    }
}
