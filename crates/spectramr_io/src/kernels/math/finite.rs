//! Whether a buffer of floats holds an infinity or NaN.

use super::super::super::core::dtype::DType;
use multiversion::multiversion;

/// The exponent bits of a float32: all set in an inf or NaN.
pub(super) const EXP32: u32 = 0x7F80_0000;

/// Whether any word of a buffer is an inf or NaN (every exponent bit set): a branch-free OR over
/// typed words at any alignment, so a clean buffer costs one read at vector speed.
pub type Scan = fn(&[u8]) -> bool;

/// The scan of `dt`'s words; `None` when `dt` is neither floating nor complex.
pub fn scan_of(dt: DType) -> Option<Scan> {
    let scan: Scan = match dt {
        DType::F16 => |b| special16(b, 0x7C00),
        DType::BF16 => |b| special16(b, 0x7F80),
        DType::F32 | DType::C64 => special32,
        DType::F64 | DType::C128 => special64,
        _ => return None,
    };
    Some(scan)
}

#[multiversion(targets("x86_64+avx512f+avx512bw", "x86_64+avx2"))]
fn special16(bytes: &[u8], exp: u16) -> bool {
    let words = bytes.as_chunks::<2>().0.iter();
    words.fold(false, |a, w| a | (u16::from_ne_bytes(*w) & exp == exp))
}

#[multiversion(targets("x86_64+avx512f+avx512bw", "x86_64+avx2"))]
pub fn special32(bytes: &[u8]) -> bool {
    let words = bytes.as_chunks::<4>().0.iter();
    words.fold(false, |a, w| a | (u32::from_ne_bytes(*w) & EXP32 == EXP32))
}

#[multiversion(targets("x86_64+avx512f+avx512bw", "x86_64+avx2"))]
fn special64(bytes: &[u8]) -> bool {
    const EXP: u64 = 0x7FF0_0000_0000_0000;
    let words = bytes.as_chunks::<8>().0.iter();
    words.fold(false, |a, w| a | (u64::from_ne_bytes(*w) & EXP == EXP))
}
