//! Decoding a MAT v5 variable's numeric data into the caller's buffer, in MATLAB's memory order
//! (`Order::F`). The selection's runs are visited in ascending file order, so a compressed body
//! is streamed forward once. A stored element type that differs from the class is converted per
//! element: an integer that does not fit the class, or a non-integer stored for an integer class,
//! raises `ValueError`. Complex data is read as two planar parts and interleaved into the
//! output's lanes.
//!
//! Peak memory: output + one scratch buffer (a compressed element's whole run, else 256 KiB per
//! thread) + the inflate state of a compressed element (about 64 KiB). A plain element's long
//! runs are split over threads.
//!
//! Equivalence: bitwise against `scipy.io.loadmat` for numeric, logical and complex variables
//! (native/tests/test_mat.py). Differences: a value stored as a float64 and converted to float32
//! is rounded, and an int64 converted to float64 loses bits above 2^53 (the same as numpy).

use super::dtype::DType;
use super::error::{Error, Result};
use super::mat5::V5;
use super::mat5_convert::{Lane, convert_plain, convert_run, mi_dtype, mi_size};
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
                None => match &mut b {
                    Bytes::Plain(file) => convert_plain(file, pos, lane, out, at, n)?,
                    stream => {
                        scratch.resize(nbytes, 0);
                        stream.read(pos, &mut scratch)?;
                        convert_run(&scratch, lane, out, at, n)?;
                    }
                },
            }
            at += n;
            Ok(())
        })?;
    }
    Ok(())
}
