//! `LearnedPatternAccelerator` (`accelerators/learned_pattern.py`): the mask is the configured
//! pattern file, nonzero = sampled, resized to the plane by torch's legacy `nearest` rule when its
//! last two dims differ. No fallback: a missing `pattern_path`, a missing file, an unreadable or
//! unsupported file each raise naming the path. The owner fell back to a centre patch plus random
//! bins whenever the path was absent, so an arm that declared a learned pattern trained on a
//! variable-density mask without a word.
//!
//! Formats: `.npy` and `.npz` (its only array), read by `core::npy`; a plain numeric dtype, shape
//! `(..., H', W')` with every leading dim 1 (one plane); and a torch `.pt`/`.pth` (one zip format)
//! holding one bare tensor, read by `core::pt_read`. float16 and bfloat16 are tested by their
//! bits, so `-0.0` is unsampled and NaN sampled. Peak memory: the file's array plus one `u8`
//! flag per pattern bin.

use super::super::core::dtype::DType;
use super::super::core::error::{Error, Result};
use super::super::core::npy::Npy;
use super::super::core::pt_read::PtTensor;
use super::super::core::reader::{Attr, Order, Reader};
use super::super::core::select::Selector;
use std::path::Path;

/// A loaded pattern: the path it came from (stamped in errors and `Debug`) and its `(ph, pw)`
/// flags, row-major, 1 sampled.
#[derive(Debug, PartialEq)]
pub struct Pattern {
    pub path: String,
    pub shape: [usize; 2],
    pub bits: Vec<u8>,
}

fn refuse(path: &str, why: impl std::fmt::Display) -> Error {
    Error::Value(format!("learned_pattern: pattern_path {path:?}: {why}"))
}

/// One element of `b` (native-endian, `dt`) as "sampled": nonzero, NaN included (torch `.bool()`).
fn nonzero(dt: DType, b: &[u8]) -> Option<bool> {
    let a = |n: usize| -> [u8; 8] {
        let mut x = [0u8; 8];
        x[..n].copy_from_slice(&b[..n]);
        x
    };
    Some(match dt {
        DType::Bool | DType::I8 | DType::U8 => b[0] != 0,
        DType::I16 | DType::U16 => b[..2] != [0, 0],
        DType::I32 | DType::U32 => b[..4] != [0; 4],
        DType::I64 | DType::U64 => b[..8] != [0; 8],
        DType::F32 => f32::from_ne_bytes(b[..4].try_into().ok()?) != 0.0,
        DType::F64 => f64::from_ne_bytes(a(8)) != 0.0,
        _ => return None,
    })
}

impl Pattern {
    /// Reads `path`; every failure names it.
    pub fn load(path: &str) -> Result<Pattern> {
        let p = Path::new(path);
        let ext = p.extension().and_then(|e| e.to_str()).unwrap_or("");
        if !matches!(ext, "npy" | "npz" | "pt" | "pth") {
            return Err(refuse(
                path,
                "unsupported pattern format (.npy, .npz, .pt, .pth)",
            ));
        }
        if !p.is_file() {
            return Err(refuse(path, "no such file"));
        }
        let sel = Selector::all();
        if matches!(ext, "pt" | "pth") {
            let src = PtTensor::open(p, &sel).map_err(|e| refuse(path, e))?;
            let half = src
                .attrs()
                .map_err(|e| refuse(path, e))?
                .iter()
                .any(|(k, v)| k == "raw_bits" && matches!(v, Attr::Bool(true)));
            return Self::from_reader(path, src, half);
        }
        Self::from_reader(
            path,
            Npy::open(p, &sel).map_err(|e| refuse(path, e))?,
            false,
        )
    }

    /// The flags of `src`'s one plane; `half` marks raw float16/bfloat16 words.
    fn from_reader<R: Reader>(path: &str, src: R, half: bool) -> Result<Pattern> {
        let lay = src.layout();
        let n = lay.shape.len();
        if n < 2 || lay.shape[..n - 2].iter().any(|&d| d != 1) {
            return Err(refuse(
                path,
                format!("shape {:?} is not one (H, W) plane", lay.shape),
            ));
        }
        let (ph, pw) = (lay.shape[n - 2], lay.shape[n - 1]);
        if ph == 0 || pw == 0 {
            return Err(refuse(path, format!("empty shape {:?}", lay.shape)));
        }
        let size = lay.dtype.size();
        let mut raw = vec![0u8; ph * pw * size];
        let (dt, order) = (lay.dtype, lay.order);
        src.read_into(&mut raw).map_err(|e| refuse(path, e))?;
        let mut bits = Vec::with_capacity(ph * pw);
        for e in raw.chunks_exact(size) {
            let v = if half {
                u16::from_ne_bytes([e[0], e[1]]) & 0x7fff != 0
            } else {
                nonzero(dt, e).ok_or_else(|| refuse(path, format!("dtype {dt:?}")))?
            };
            bits.push(u8::from(v));
        }
        if order == Order::F {
            bits = (0..ph * pw).map(|i| bits[(i % pw) * ph + i / pw]).collect();
        }
        Ok(Pattern {
            path: path.into(),
            shape: [ph, pw],
            bits,
        })
    }

    /// The pattern on one `(h, w)` plane: as stored, or nearest-resized (torch's legacy rule,
    /// `src = min(floor(dst * (in / out)), in - 1)` in float32).
    pub fn mask_into(&self, h: usize, w: usize, out: &mut [u8]) -> Result<()> {
        if out.len() != h * w {
            return Err(Error::Value(format!(
                "{} mask bins for a {h}x{w} plane",
                out.len()
            )));
        }
        let [ph, pw] = self.shape;
        let src = |o: usize, i: usize, d: usize| {
            let s = i as f32 / o as f32;
            ((d as f32 * s).floor() as usize).min(i - 1)
        };
        let cols: Vec<usize> = (0..w).map(|x| src(w, pw, x)).collect();
        for y in 0..h {
            let r = src(h, ph, y) * pw;
            for (x, &c) in cols.iter().enumerate() {
                out[y * w + x] = self.bits[r + c];
            }
        }
        Ok(())
    }
}
