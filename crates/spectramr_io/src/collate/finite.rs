//! The image collate's final check (`ImageCollateStrategy.collate`, `validate_nans`): how many
//! elements of a floating or complex key are non-finite, and how many of those are NaN, with the
//! owner's message. A complex element is finite when both parts are and NaN when either is, as
//! `torch.isfinite` / `torch.isnan` decide. Counts are integer sums over runs, so they do not
//! depend on the thread count. Peak memory: none beyond one count per thread.
//! Equivalence: the owner's counts and message.

use super::super::core::dtype::DType;
use super::super::core::error::Error;
use super::super::core::scoped_par::{map_runs, threads_for};
use super::super::kernels::math::finite::scan_of;
use super::super::sample::pyrepr;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Bad {
    pub nonfinite: u64,
    pub nan: u64,
}

impl std::ops::Add for Bad {
    type Output = Bad;
    fn add(self, o: Bad) -> Bad {
        Bad {
            nonfinite: self.nonfinite + o.nonfinite,
            nan: self.nan + o.nan,
        }
    }
}

impl Bad {
    pub fn times(self, k: u64) -> Bad {
        Bad {
            nonfinite: self.nonfinite * k,
            nan: self.nan * k,
        }
    }
}

/// `(finite, nan)` of one IEEE value given its bits, exponent mask and mantissa mask.
#[inline(always)]
fn ieee(bits: u64, exp: u64, man: u64) -> (bool, bool) {
    let special = bits & exp == exp;
    (!special, special && bits & man != 0)
}

fn part(b: &[u8]) -> (bool, bool) {
    match b.len() {
        2 => ieee(u64::from(u16::from_ne_bytes([b[0], b[1]])), 0x7C00, 0x03FF),
        4 => ieee(
            u64::from(u32::from_ne_bytes(b.try_into().unwrap_or_default())),
            0x7F80_0000,
            0x007F_FFFF,
        ),
        _ => ieee(
            u64::from_ne_bytes(b.try_into().unwrap_or_default()),
            0x7FF0_0000_0000_0000,
            0x000F_FFFF_FFFF_FFFF,
        ),
    }
}

fn bf16(b: &[u8]) -> (bool, bool) {
    ieee(u64::from(u16::from_ne_bytes([b[0], b[1]])), 0x7F80, 0x007F)
}

/// The NaN and non-finite counts of `bytes` holding `dt`; `None` when `dt` is neither floating
/// nor complex (the owner skips those keys).
pub fn count(dt: DType, bytes: &[u8], threads: usize) -> Option<Bad> {
    let (unit, parts): (usize, usize) = match dt {
        DType::F16 | DType::BF16 => (2, 1),
        DType::F32 => (4, 1),
        DType::F64 => (8, 1),
        DType::C64 => (4, 2),
        DType::C128 => (8, 2),
        _ => return None,
    };
    let scan = scan_of(dt)?;
    let classify = if dt == DType::BF16 { bf16 } else { part };
    let t = threads_for(bytes.len(), threads);
    // Runs of whole 16-byte units, which every word width divides; the tail is whole words too.
    let (units, tail) = bytes.as_chunks::<16>();
    let special = scan(tail)
        || map_runs(units, t, |run| scan(run.as_flattened()))
            .into_iter()
            .any(|s| s);
    if !special {
        return Some(Bad::default());
    }
    Some(match unit * parts {
        2 => counted::<2>(bytes, unit, classify, t),
        4 => counted::<4>(bytes, unit, classify, t),
        8 => counted::<8>(bytes, unit, classify, t),
        _ => counted::<16>(bytes, unit, classify, t),
    })
}

fn counted<const E: usize>(
    bytes: &[u8],
    unit: usize,
    classify: fn(&[u8]) -> (bool, bool),
    threads: usize,
) -> Bad {
    let (elems, _) = bytes.as_chunks::<E>();
    let sums = map_runs(elems, threads, |run| {
        let mut b = Bad::default();
        for e in run {
            let (mut fin, mut nan) = (true, false);
            for p in e.chunks_exact(unit) {
                let (f, n) = classify(p);
                fin &= f;
                nan |= n;
            }
            b.nonfinite += u64::from(!fin);
            b.nan += u64::from(nan);
        }
        b
    });
    sums.into_iter().fold(Bad::default(), |a, b| a + b)
}

/// The owner's refusal of a batch key carrying non-finite values.
pub fn refuse(
    key: &str,
    bad: Bad,
    numel: usize,
    n_items: usize,
    shape: &[usize],
    dt: DType,
) -> Error {
    let dims: Vec<f64> = shape.iter().map(|&d| d as f64).collect();
    let shape = pyrepr::tuple(&dims, true);
    Error::Value(format!(
        "[COLLATE] Key {} carries {}/{numel} non-finite values ({} NaN, {} +/-inf) in a batch of \
         {n_items} sample(s); shape={shape}, dtype=torch.{}. The batch was NOT repaired: \
         substituting zeros here would train the model on fabricated background and hide the \
         corrupt source volume. Find the offending file (the dataset layer logs the path on \
         load) and exclude or re-export it, or set data.collation.validate_nans: false to pass \
         the values through unmodified.",
        pyrepr::string(key),
        bad.nonfinite,
        bad.nan,
        bad.nonfinite - bad.nan,
        dt.name()
    ))
}
