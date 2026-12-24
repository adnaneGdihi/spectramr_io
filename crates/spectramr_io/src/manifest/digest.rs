//! blake2b-256 as lowercase hex, the digest `datasets/index.rs` and `plan/spec.rs` use: the
//! manifest, the record table and the tree are named by it.

use blake2b_simd::Params;

pub const ALGORITHM: &str = "blake2b-256";

fn params() -> Params {
    let mut p = Params::new();
    p.hash_length(32);
    p
}

pub fn hex(bytes: &[u8]) -> String {
    params().hash(bytes).to_hex().to_string()
}

/// A digest fed piece by piece.
pub struct Stream(blake2b_simd::State);

impl Stream {
    pub fn new() -> Self {
        Stream(params().to_state())
    }

    pub fn update(&mut self, bytes: &[u8]) {
        self.0.update(bytes);
    }

    pub fn finish(&self) -> String {
        self.0.finalize().to_hex().to_string()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn matches_the_index_digest_and_streams() {
        // blake2b-256("abc"), RFC 7693 appendix style vector for a 32-byte output.
        assert_eq!(
            hex(b"abc"),
            "bddd813c634239723171ef3fee98579b94964e3bb1cb3e427262c8c068d52319"
        );
        let mut s = Stream::new();
        s.update(b"a");
        s.update(b"bc");
        assert_eq!(s.finish(), hex(b"abc"));
    }
}
