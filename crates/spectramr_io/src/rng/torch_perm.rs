//! `torch.randperm(n, generator=g)` on the CPU, for `g` seeded by `g.manual_seed(seed)`: the
//! MT19937 engine of `at::mt19937` (`init_genrand` seeding, one 32-bit word per draw) and the
//! Fisher-Yates loop of `randperm_cpu` (`z = random() % (n - i)`, swap `i` and `i + z`). The
//! owners that fix a seed (`LinearKSpaceAccelerator`'s 99999) are reproduced bitwise by it,
//! without reading torch. Valid for the installed torch's small-`n` path only (`n < 2^32 / 20`);
//! larger `n` takes torch's 64-bit path, which this does not implement and so refuses.
//! Peak memory: the `n` indices.

use super::super::core::error::{Error, Result};

const N: usize = 624;
const M: usize = 397;

pub(super) struct Mt19937 {
    state: [u32; N],
    next: usize,
}

impl Mt19937 {
    pub(super) fn new(seed: u32) -> Self {
        let mut state = [0u32; N];
        state[0] = seed;
        for i in 1..N {
            let prev = state[i - 1];
            state[i] = 1_812_433_253u32
                .wrapping_mul(prev ^ (prev >> 30))
                .wrapping_add(i as u32);
        }
        Self { state, next: N }
    }

    /// CPython's `init_by_array(key)` (what `random.seed(int)` runs), `key` the seed's 32-bit
    /// words, least significant first, at least one.
    pub(super) fn from_key(key: &[u32]) -> Self {
        debug_assert!(!key.is_empty());
        let mut s = Self::new(19_650_218);
        let (mut i, mut j) = (1usize, 0usize);
        for _ in 0..N.max(key.len()) {
            let prev = s.state[i - 1];
            s.state[i] = (s.state[i] ^ (prev ^ (prev >> 30)).wrapping_mul(1_664_525))
                .wrapping_add(key[j])
                .wrapping_add(j as u32);
            i += 1;
            j += 1;
            if i >= N {
                s.state[0] = s.state[N - 1];
                i = 1;
            }
            if j >= key.len() {
                j = 0;
            }
        }
        for _ in 0..N - 1 {
            let prev = s.state[i - 1];
            s.state[i] = (s.state[i] ^ (prev ^ (prev >> 30)).wrapping_mul(1_566_083_941))
                .wrapping_sub(i as u32);
            i += 1;
            if i >= N {
                s.state[0] = s.state[N - 1];
                i = 1;
            }
        }
        s.state[0] = 0x8000_0000;
        s
    }

    fn twist(&mut self) {
        for k in 0..N {
            let y = (self.state[k] & 0x8000_0000) | (self.state[(k + 1) % N] & 0x7fff_ffff);
            let mag = if y & 1 == 1 { 0x9908_b0df } else { 0 };
            self.state[k] = self.state[(k + M) % N] ^ (y >> 1) ^ mag;
        }
        self.next = 0;
    }

    pub(super) fn random(&mut self) -> u32 {
        if self.next >= N {
            self.twist();
        }
        let mut y = self.state[self.next];
        self.next += 1;
        y ^= y >> 11;
        y ^= (y << 7) & 0x9d2c_5680;
        y ^= (y << 15) & 0xefc6_0000;
        y ^ (y >> 18)
    }
}

/// The largest `n` served: torch switches algorithm at `u32::MAX / 20`.
pub const MAX_N: usize = (u32::MAX / 20) as usize;

/// `torch.randperm(n, generator=Generator().manual_seed(seed))`.
pub fn torch_randperm(seed: u32, n: usize) -> Result<Vec<i64>> {
    if n >= MAX_N {
        return Err(Error::Value(format!(
            "torch_randperm serves n < {MAX_N} (torch's 32-bit path), got {n}"
        )));
    }
    let mut mt = Mt19937::new(seed);
    let mut perm: Vec<i64> = (0..n as i64).collect();
    for i in 0..n.saturating_sub(1) {
        let z = mt.random() as usize % (n - i);
        perm.swap(i, i + z);
    }
    Ok(perm)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// First six values of `torch.randperm(n, generator=g.manual_seed(99999))`, torch 2.14.
    const GOLDEN: [(usize, [i64; 6]); 4] = [
        (1000, [307, 881, 790, 226, 538, 392]),
        (4096, [3403, 953, 240, 1364, 886, 734]),
        (60000, [23307, 44363, 978, 45338, 15878, 32802]),
        (65000, [13307, 62325, 30094, 29606, 22662, 25512]),
    ];

    #[test]
    fn it_reproduces_torchs_randperm_for_seed_99999() {
        for (n, head) in GOLDEN {
            assert_eq!(torch_randperm(99_999, n).unwrap()[..6], head, "n = {n}");
        }
        assert_eq!(torch_randperm(99_999, 5).unwrap(), [2, 1, 4, 0, 3]);
    }

    #[test]
    fn it_is_a_permutation_and_handles_the_edges() {
        let mut p = torch_randperm(7, 5000).unwrap();
        p.sort_unstable();
        assert!(p.iter().enumerate().all(|(i, &v)| v == i as i64));
        assert_eq!(torch_randperm(7, 0).unwrap(), Vec::<i64>::new());
        assert_eq!(torch_randperm(7, 1).unwrap(), [0]);
    }

    #[test]
    fn a_length_on_torchs_other_path_is_refused() {
        let e = torch_randperm(1, MAX_N).unwrap_err().to_string();
        assert!(e.contains("torch's 32-bit path"), "{e}");
    }
}
