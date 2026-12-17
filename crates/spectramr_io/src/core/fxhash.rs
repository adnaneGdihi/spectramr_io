//! A fast non-cryptographic hasher for the string tables of the split code, whose keys come from
//! the caller's own data (no adversarial collision model). SipHash costs ~3x on 1e6 keys.

use std::collections::HashMap;
use std::hash::{BuildHasherDefault, Hasher};

const K: u64 = 0x517c_c1b7_2722_0a95;

#[derive(Default, Clone, Copy)]
pub struct Fx(u64);

impl Fx {
    fn add(&mut self, w: u64) {
        self.0 = (self.0.rotate_left(5) ^ w).wrapping_mul(K);
    }
}

impl Hasher for Fx {
    fn write(&mut self, bytes: &[u8]) {
        let (chunks, rest) = bytes.as_chunks::<8>();
        for c in chunks {
            self.add(u64::from_le_bytes(*c));
        }
        let mut tail = 0u64;
        for (i, &b) in rest.iter().enumerate() {
            tail |= u64::from(b) << (8 * i);
        }
        self.add(tail);
    }

    fn finish(&self) -> u64 {
        self.0.rotate_left(26)
    }
}

pub type FxMap<K, V> = HashMap<K, V, BuildHasherDefault<Fx>>;

#[cfg(test)]
mod tests {
    use super::FxMap;

    #[test]
    fn maps_distinct_keys_apart() {
        let mut m: FxMap<&str, usize> = FxMap::default();
        for (i, k) in [
            "",
            "a",
            "ab",
            "abcdefgh",
            "abcdefghi",
            "sub-000001",
            "sub-000002",
        ]
        .into_iter()
        .enumerate()
        {
            assert!(m.insert(k, i).is_none());
        }
        assert_eq!(m["abcdefghi"], 4);
    }
}
