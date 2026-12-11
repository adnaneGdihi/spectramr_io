//! Little-endian integer reads for the binary readers (`.npz` zip records, TWIX headers, HDF5
//! fixed-array indexes).

/// `N` bytes at `at`, zeros past the end: every caller reads inside a record whose length it
/// checked, so the fallback is never the value of a well-formed file.
fn bytes<const N: usize>(b: &[u8], at: usize) -> [u8; N] {
    b.get(at..at + N)
        .and_then(|s| s.try_into().ok())
        .unwrap_or([0; N])
}

pub fn u16_at(b: &[u8], at: usize) -> u16 {
    u16::from_le_bytes(bytes(b, at))
}

pub fn u32_at(b: &[u8], at: usize) -> u32 {
    u32::from_le_bytes(bytes(b, at))
}

pub fn u64_at(b: &[u8], at: usize) -> u64 {
    u64::from_le_bytes(bytes(b, at))
}

/// All of `b` (at most 8 bytes) as one unsigned integer: HDF5's offset- and length-sized fields.
pub fn uint(b: &[u8]) -> u64 {
    b.iter()
        .rev()
        .fold(0u64, |acc, &x| (acc << 8) | u64::from(x))
}
