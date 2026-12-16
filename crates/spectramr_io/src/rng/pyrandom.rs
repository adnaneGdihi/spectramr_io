//! CPython's `random.Random(seed)` for a non-negative integer seed, bitwise: the MT19937 engine
//! seeded by `init_by_array` over the seed's 32-bit words, `getrandbits`, `_randbelow` (draw
//! `bit_length(n)` bits, resample while `>= n`) and `shuffle` (`for i in reversed(range(1,
//! len)): j = randbelow(i + 1); swap x[i], x[j]`).
//!
//! The crate pins this algorithm as CPython 3.11/3.12 run it; a later CPython that changes
//! `_randbelow` or `shuffle` would move every split seeded through here, which the parity tests
//! against the installed interpreter catch. Seeds are `0..2**64`.

use super::mt19937::Mt19937;

pub(crate) struct PyRandom(Mt19937);

impl PyRandom {
    pub(crate) fn new(seed: u64) -> Self {
        let (lo, hi) = (seed as u32, (seed >> 32) as u32);
        // CPython keys on `abs(seed)`'s words: one word below 2**32, seed 0 included.
        let key: &[u32] = if hi == 0 { &[lo] } else { &[lo, hi] };
        Self(Mt19937::from_key(key))
    }

    /// `getrandbits(k)` for `k <= 64`: the top `k` bits of one word, or two words low first.
    pub(super) fn getrandbits(&mut self, k: u32) -> u64 {
        assert!(k <= 64, "getrandbits serves k <= 64, got {k}");
        match k {
            0 => 0,
            1..=32 => u64::from(self.0.random() >> (32 - k)),
            _ => {
                let low = u64::from(self.0.random());
                low | (u64::from(self.0.random() >> (64 - k)) << 32)
            }
        }
    }

    /// `_randbelow(n)` (`_randbelow_with_getrandbits`): uniform on `0..n`, `0` for `n == 0`.
    fn randbelow(&mut self, n: u64) -> u64 {
        if n == 0 {
            return 0;
        }
        let k = 64 - n.leading_zeros();
        loop {
            let r = self.getrandbits(k);
            if r < n {
                return r;
            }
        }
    }

    /// `shuffle(x)` in place.
    pub(crate) fn shuffle<T>(&mut self, x: &mut [T]) {
        for i in (1..x.len()).rev() {
            let j = self.randbelow(i as u64 + 1) as usize;
            x.swap(i, j);
        }
    }
}

/// `list(range(n))` shuffled by `random.Random(seed).shuffle`.
pub(crate) fn shuffled_range(n: usize, seed: u64) -> Vec<usize> {
    let mut v: Vec<usize> = (0..n).collect();
    PyRandom::new(seed).shuffle(&mut v);
    v
}
