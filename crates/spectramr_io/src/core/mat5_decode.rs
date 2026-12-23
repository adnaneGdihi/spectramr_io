//! Decoding a MAT v5 variable's numeric data into the caller's buffer, in MATLAB's memory order
//! (`Order::F`). The selection's runs are visited in ascending file order, so a compressed body
//! is streamed forward once. A stored element type that differs from the class is converted per
//! element: an integer that does not fit the class, or a non-integer stored for an integer class,
//! raises `ValueError`. Complex data is read as two planar parts and interleaved into the
//! output's lanes.
//!
//! Peak memory: output + one run's stored bytes (a scratch buffer reused across runs) + the
//! inflate state of a compressed element (about 64 KiB). Long plain reads are split over threads.
//!
//! Equivalence: bitwise against `scipy.io.loadmat` for numeric, logical and complex variables
//! (native/tests/test_mat.py). Differences: a value stored as a float64 and converted to float32
//! is rounded, and an int64 converted to float64 loses bits above 2^53 (the same as numpy).

use super::dtype::DType;
use super::error::{Error, Result};
use super::mat5::V5;
use super::mat5_stream::Bytes;
use super::select::{Dim, for_each_run};

/// A located numeric data element: its stored type, the logical position and byte count.
#[derive(Clone, Copy, Debug)]
pub struct Part {
    pub mi: u32,
    pub pos: u64,
    pub n: u64,
    /// The data of a small element (at most four bytes), read with its tag.
    pub inline: Option<[u8; 4]>,
}

/// The stored size of a MAT numeric type code, or `None` for a code that is not numeric.
pub fn mi_size(mi: u32) -> Option<u64> {
    match mi {
        1 | 2 => Some(1),
        3 | 4 => Some(2),
        5..=7 => Some(4),
        9 | 12 | 13 => Some(8),
        _ => None,
    }
}

fn mi_dtype(mi: u32) -> Option<DType> {
    Some(match mi {
        1 => DType::I8,
        2 => DType::U8,
        3 => DType::I16,
        4 => DType::U16,
        5 => DType::I32,
        6 => DType::U32,
        7 => DType::F32,
        9 => DType::F64,
        12 => DType::I64,
        13 => DType::U64,
        _ => return None,
    })
}

/// A stored value before it is converted to the output's element type.
#[derive(Clone, Copy)]
enum Num {
    I(i128),
    F(f64),
}

/// Exactly `N` bytes of `s` in little-endian order, reversing a big-endian file's bytes.
fn ld<const N: usize>(s: &[u8], big: bool) -> Result<[u8; N]> {
    let mut a: [u8; N] = s
        .get(..N)
        .and_then(|b| b.try_into().ok())
        .ok_or_else(|| Error::Value("MAT element is shorter than its type".into()))?;
    if big {
        a.reverse();
    }
    Ok(a)
}

fn read_num(s: &[u8], mi: u32, big: bool) -> Result<Num> {
    Ok(match mi {
        1 => Num::I(i128::from(i8::from_le_bytes(ld::<1>(s, big)?))),
        2 => Num::I(i128::from(u8::from_le_bytes(ld::<1>(s, big)?))),
        3 => Num::I(i128::from(i16::from_le_bytes(ld::<2>(s, big)?))),
        4 => Num::I(i128::from(u16::from_le_bytes(ld::<2>(s, big)?))),
        5 => Num::I(i128::from(i32::from_le_bytes(ld::<4>(s, big)?))),
        6 => Num::I(i128::from(u32::from_le_bytes(ld::<4>(s, big)?))),
        7 => Num::F(f64::from(f32::from_le_bytes(ld::<4>(s, big)?))),
        9 => Num::F(f64::from_le_bytes(ld::<8>(s, big)?)),
        12 => Num::I(i128::from(i64::from_le_bytes(ld::<8>(s, big)?))),
        13 => Num::I(i128::from(u64::from_le_bytes(ld::<8>(s, big)?))),
        other => {
            return Err(Error::Unsupported(format!(
                "MAT data type {other} is not numeric"
            )));
        }
    })
}

/// The range a lane stores: bool is a byte and a dtype without one takes the widest.
fn lane_range(dt: DType) -> (i128, i128) {
    match dt {
        DType::Bool => (0, u8::MAX.into()),
        _ => dt.int_range().unwrap_or((0, u64::MAX.into())),
    }
}

fn to_int(v: Num, dt: DType) -> Result<i128> {
    match v {
        Num::I(i) => Ok(i),
        Num::F(f) if f.is_finite() && f.fract() == 0.0 && f.abs() < 2f64.powi(64) => Ok(f as i128),
        Num::F(f) => Err(Error::Value(format!(
            "value {f} is not an integer for {}",
            dt.name()
        ))),
    }
}

fn num_f64(v: Num) -> f64 {
    match v {
        Num::I(i) => i as f64,
        Num::F(f) => f,
    }
}

/// Copies `src` into `dst`, which must be exactly one lane wide.
fn put(dst: &mut [u8], src: &[u8]) -> Result<()> {
    if dst.len() != src.len() {
        return Err(Error::Value(
            "internal: output lane has the wrong width".into(),
        ));
    }
    dst.copy_from_slice(src);
    Ok(())
}

/// Writes `v` as `dt` into `dst`, which is exactly one lane of the output element.
fn encode(v: Num, dt: DType, dst: &mut [u8]) -> Result<()> {
    match dt {
        DType::F32 => put(dst, &(num_f64(v) as f32).to_le_bytes()),
        DType::F64 => put(dst, &num_f64(v).to_le_bytes()),
        _ => {
            let i = to_int(v, dt)?;
            let (lo, hi) = lane_range(dt);
            if i < lo || i > hi {
                return Err(Error::Value(format!(
                    "value {i} is out of range for {}",
                    dt.name()
                )));
            }
            put(dst, &(i as u128).to_le_bytes()[..dt.size()])
        }
    }
}

/// One lane of the output: `dt` written at byte `off` of each `esz`-byte element, `w` wide.
#[derive(Clone, Copy)]
struct Lane {
    dt: DType,
    esz: usize,
    off: usize,
    w: usize,
    complex: bool,
    big: bool,
    mi: u32,
}

/// Writes each `W`-byte part of `src` as part `lane` (0 real, 1 imaginary) of each pair in `dst`.
fn interleave<const W: usize>(src: &[u8], dst: &mut [u8], lane: usize) {
    let pairs = dst.as_chunks_mut::<W>().0.as_chunks_mut::<2>().0;
    for (s, pair) in src.as_chunks::<W>().0.iter().zip(pairs) {
        pair[lane] = *s;
    }
}

/// Converts `n` stored elements of `src` into the output from element `at`.
fn convert_run(src: &[u8], lane: Lane, out: &mut [u8], at: usize, n: usize) -> Result<()> {
    let ssz = mi_size(lane.mi).unwrap_or(1) as usize;
    let same = !lane.big && mi_dtype(lane.mi) == Some(lane.dt);
    let small_out = || Error::Value("output buffer is smaller than the selection".into());
    let short_run = || Error::Value("stored run is shorter than the selection".into());
    if same && !lane.complex {
        let end = at
            .checked_add(n)
            .and_then(|e| e.checked_mul(lane.esz))
            .ok_or_else(|| Error::Value("output offset overflows".into()))?;
        let dst = out.get_mut(at * lane.esz..end).ok_or_else(small_out)?;
        dst.copy_from_slice(src.get(..dst.len()).ok_or_else(short_run)?);
        return Ok(());
    }
    // MATLAB stores real and imaginary parts apart: same type and order is a plain interleave.
    if same {
        let src = src.get(..n * ssz).ok_or_else(short_run)?;
        let dst = out
            .get_mut(at * lane.esz..(at + n) * lane.esz)
            .ok_or_else(small_out)?;
        match lane.w {
            4 => interleave::<4>(src, dst, lane.off / 4),
            8 => interleave::<8>(src, dst, lane.off / 8),
            w => return Err(Error::Value(format!("no MAT part is {w} bytes wide"))),
        }
        return Ok(());
    }
    for i in 0..n {
        let s = src
            .get(i * ssz..(i + 1) * ssz)
            .ok_or_else(|| Error::Value("stored run is shorter than the selection".into()))?;
        let v = read_num(s, lane.mi, lane.big)?;
        let e = at + i;
        let start = e * lane.esz + lane.off;
        let dst = out
            .get_mut(start..start + lane.w)
            .ok_or_else(|| Error::Value("output buffer is smaller than the selection".into()))?;
        encode(v, lane.dt, dst)?;
    }
    Ok(())
}

/// Decodes the selection of `v` into `out`, which holds exactly `v.layout()` bytes.
pub fn decode(v: &V5, out: &mut [u8]) -> Result<()> {
    let mut b = match v.zlib {
        Some((s, l)) => Bytes::zlib(&v.file, s, l),
        None => Bytes::Plain(&v.file),
    };
    let shape: Vec<usize> = v.m.dims.iter().rev().copied().collect();
    let dims: Vec<Dim> = v.dims.iter().rev().copied().collect();
    let esz = v.out_dt.size();
    let (lane_dt, lane_w) = match (v.m.complex, v.out_dt) {
        (true, DType::C64) => (DType::F32, esz / 2),
        (true, _) => (DType::F64, esz / 2),
        _ => (v.out_dt, esz),
    };
    let mut scratch = Vec::new();
    for (k, part) in v.m.re.iter().chain(v.m.im.iter()).enumerate() {
        let ssz = mi_size(part.mi).ok_or_else(|| {
            Error::Unsupported(format!("MAT data type {} is not numeric", part.mi))
        })?;
        let lane = Lane {
            dt: lane_dt,
            esz,
            off: k * lane_w,
            w: lane_w,
            complex: v.m.complex,
            big: v.big,
            mi: part.mi,
        };
        let mut at = 0usize;
        for_each_run(&shape, &dims, |src, n| -> Result<()> {
            let nbytes = n
                .checked_mul(ssz as usize)
                .ok_or_else(|| Error::Value("selection run overflows".into()))?;
            let pos = (src as u64)
                .checked_mul(ssz)
                .and_then(|o| part.pos.checked_add(o))
                .ok_or_else(|| Error::Value("MAT data offset overflows".into()))?;
            let direct = !lane.complex
                && !lane.big
                && part.inline.is_none()
                && mi_dtype(lane.mi) == Some(lane.dt);
            match part.inline {
                _ if direct => {
                    let start = at * esz;
                    let dst = out.get_mut(start..start + nbytes).ok_or_else(|| {
                        Error::Value("output buffer is smaller than the selection".into())
                    })?;
                    b.read(pos, dst)?;
                }
                Some(inl) => {
                    let start = src * ssz as usize;
                    let bytes = inl
                        .get(start..start + nbytes)
                        .ok_or_else(|| Error::Value("small MAT element is short".into()))?;
                    convert_run(bytes, lane, out, at, n)?;
                }
                None => {
                    scratch.resize(nbytes, 0);
                    b.read(pos, &mut scratch)?;
                    convert_run(&scratch, lane, out, at, n)?;
                }
            }
            at += n;
            Ok(())
        })?;
    }
    Ok(())
}
