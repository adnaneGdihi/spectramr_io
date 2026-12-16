//! Standard-alphabet base64 (RFC 4648) as GIFTI `Data` text holds it: ASCII whitespace between
//! the characters is skipped, `=` pads the last group, and every other byte raises.
//!
//! Peak memory: the decoded bytes (three quarters of the text). Differences from Python's
//! `base64.b64decode`, pinned in `base64_tests.rs`: it drops stray non-alphabet bytes without a
//! word where this raises, and both refuse a group with wrong padding.

use super::error::{Error, Result};

const BAD: u8 = 0xFF;

const fn table() -> [u8; 256] {
    let mut t = [BAD; 256];
    let mut i = 0;
    while i < 64 {
        let c = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/"[i];
        t[c as usize] = i as u8;
        i += 1;
    }
    t
}

static VALUE: [u8; 256] = table();

fn bad<T>(what: String) -> Result<T> {
    Err(Error::Value(format!("base64: {what}")))
}

/// The bytes `text` encodes.
pub fn decode(text: &[u8]) -> Result<Vec<u8>> {
    let mut out = Vec::new();
    if out.try_reserve_exact(text.len() / 4 * 3).is_err() {
        return bad(format!("cannot allocate for {} characters", text.len()));
    }
    let (mut acc, mut bits, mut symbols, mut pad) = (0u32, 0u32, 0usize, 0usize);
    for (at, &c) in text.iter().enumerate() {
        if c.is_ascii_whitespace() {
            continue;
        }
        if c == b'=' {
            pad += 1;
            continue;
        }
        let v = VALUE[usize::from(c)];
        if v == BAD || pad > 0 {
            return bad(format!("byte {c:#04x} at offset {at} is not valid here"));
        }
        symbols += 1;
        acc = (acc << 6) | u32::from(v);
        bits += 6;
        if bits >= 8 {
            bits -= 8;
            out.push((acc >> bits) as u8);
            acc &= (1 << bits) - 1;
        }
    }
    let tail = symbols % 4;
    let ok = matches!((tail, pad), (0, 0) | (2, 2) | (3, 1));
    if !ok {
        return bad(format!(
            "{symbols} characters and {pad} padding do not close a group"
        ));
    }
    Ok(out)
}

#[cfg(test)]
#[path = "base64_tests.rs"]
mod tests;
