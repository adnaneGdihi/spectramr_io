//! Seed derivation, byte-identical to `spectramr.core.seeding._hash` (which `derive_seed` and
//! `SeedPlan.stream` call): blake2b with an 8-byte digest and the personalisation `_PERSON`, over
//! `(SEED_FORMULA, root, name, *scope)`, each item framed as tag (`i` or `s`) + 8-byte big-endian
//! payload length + payload; the seed is the big-endian digest shifted right by one (63 bits).
//!
//! An integer's payload is Python's `str(int)`, so any size is exact through [`Item::Dec`].
//! Stream-name and scope-arity validation stay with the Python owner (`seeding._spec`); this is
//! the hash alone. Verbatim streams (`StreamSpec.verbatim`) are not hashed and not covered here.

/// The formula tag hashed first; changing it changes every derived seed.
use super::super::core::error::{Error, Result};
pub const SEED_FORMULA: &str = "spectramr-seed/1";
/// blake2b personalisation (zero-padded to 16 bytes, as `hashlib` does).
pub const PERSON: &[u8] = b"spectramr-seed";

/// One hashed item: an integer or a string.
#[derive(Clone, Copy, Debug)]
pub enum Item<'a> {
    Int(i128),
    /// An integer of any size as Python's `str(int)`: `-?[1-9][0-9]*` or `0`.
    Dec(&'a str),
    Str(&'a str),
}

/// `text` is exactly what Python's `str()` prints for some int.
pub fn is_canonical_decimal(text: &str) -> bool {
    let digits = text.strip_prefix('-').unwrap_or(text);
    let well_formed = !digits.is_empty()
        && digits.bytes().all(|b| b.is_ascii_digit())
        && (digits == "0" || !digits.starts_with('0'));
    well_formed && text != "-0"
}

fn frame(state: &mut blake2b_simd::State, tag: u8, payload: &[u8]) {
    state.update(&[tag]);
    state.update(&(payload.len() as u64).to_be_bytes());
    state.update(payload);
}

fn feed(state: &mut blake2b_simd::State, item: Item<'_>) -> Result<()> {
    match item {
        Item::Int(v) => frame(state, b'i', v.to_string().as_bytes()),
        Item::Dec(t) => {
            if !is_canonical_decimal(t) {
                return Err(Error::Value(format!(
                    "{t:?} is not a canonical decimal integer"
                )));
            }
            frame(state, b'i', t.as_bytes());
        }
        Item::Str(s) => frame(state, b's', s.as_bytes()),
    }
    Ok(())
}

/// The 63-bit seed of stream `name` under `root` with `scope` (Python `_hash(root, name, scope)`).
pub fn derive_seed(root: Item<'_>, name: &str, scope: &[Item<'_>]) -> Result<u64> {
    let mut state = blake2b_simd::Params::new()
        .hash_length(8)
        .personal(PERSON)
        .to_state();
    feed(&mut state, Item::Str(SEED_FORMULA))?;
    feed(&mut state, root)?;
    feed(&mut state, Item::Str(name))?;
    for &item in scope {
        feed(&mut state, item)?;
    }
    let hash = state.finalize();
    let mut digest = [0u8; 8];
    digest.copy_from_slice(hash.as_bytes());
    Ok(u64::from_be_bytes(digest) >> 1)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn canonical_decimal_matches_python_str() {
        for ok in ["0", "7", "-7", "18446744073709551616", "-1"] {
            assert!(is_canonical_decimal(ok), "{ok}");
        }
        for bad in ["", "-", "-0", "007", "+1", "1.0", " 1", "1_000"] {
            assert!(!is_canonical_decimal(bad), "{bad}");
        }
    }

    #[test]
    fn int_and_its_decimal_text_hash_alike() {
        let a = derive_seed(Item::Int(-42), "mask", &[Item::Int(1 << 70)]).unwrap();
        let t = (1i128 << 70).to_string();
        let b = derive_seed(Item::Dec("-42"), "mask", &[Item::Dec(&t)]).unwrap();
        assert_eq!(a, b);
        assert!(a < 1 << 63);
    }

    #[test]
    fn int_and_string_items_are_distinct() {
        let a = derive_seed(Item::Int(1), "noise", &[Item::Int(5)]).unwrap();
        let b = derive_seed(Item::Int(1), "noise", &[Item::Str("5")]).unwrap();
        assert_ne!(a, b);
    }

    #[test]
    fn malformed_decimal_is_refused() {
        assert!(derive_seed(Item::Dec("01"), "mask", &[]).is_err());
    }
}
