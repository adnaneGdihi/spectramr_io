//! `PhysicsInformedMasking`'s mask for one `(n1, n2)` plane, held in the per-instance cache the
//! owner keeps (`_mask_cache`; the SLE mask costs `O(shots * steps^2)`). The geometry is
//! [`masks::loader::plane`](crate::masks::loader::plane); one [`LoaderMask`] is shared by every
//! call of one transform and caches each shape's mask.
//!
//! A pattern that follows the acquired lines (`equispaced`) is cut to the item's acquired window
//! ([`LoaderMask::within`]), one mask per shape and window. Its realised acceleration counts the
//! acquired lines, not the zero-padded grid: 195 of M4Raw's 256 columns.

use super::super::super::core::error::{Error, Result};
use super::super::super::masks::loader::{self, Pattern};
use super::super::super::masks::rules::{AcsRule, acs_lines};
use std::collections::HashMap;
use std::ops::Range;
use std::sync::{Arc, Mutex};

/// One shape's mask: `(n1 * n2)` float32 0/1, the realised acceleration, the SLE shots.
pub struct Built {
    pub mask: Vec<f32>,
    /// The same 0/1 bins packed eight to a byte, LSB first: the device stage's upload.
    pub bits: Vec<u8>,
    pub realised: f64,
    pub shots: usize,
}

/// Why an item's acquired lines cannot carry the lattice; the numbers are the device's status.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LineFault {
    NoLine = 1,
    Gap = 2,
    Band = 3,
}

impl LineFault {
    pub const ALL: [(LineFault, &'static str); 3] = [
        (Self::NoLine, "no phase-encode line was acquired (all zero)"),
        (
            Self::Gap,
            "the acquired lines have a gap, so this k-space is already undersampled and \
             'equispaced' lines cannot be drawn from it",
        ),
        (
            Self::Band,
            "the center_fraction block reaches outside the acquired lines, so it cannot be \
             fully sampled",
        ),
    ];

    pub fn text(self) -> &'static str {
        Self::ALL[self as usize - 1].1
    }
}

/// The contiguous range of the acquired lines `on`, which must hold the whole `band`.
pub fn acquired_window(
    on: &[bool],
    band: &Range<usize>,
) -> std::result::Result<Range<usize>, LineFault> {
    let start = on.iter().position(|&v| v).ok_or(LineFault::NoLine)?;
    let end = on.iter().rposition(|&v| v).map_or(start, |l| l + 1);
    if on[start..end].iter().any(|&v| !v) {
        return Err(LineFault::Gap);
    }
    if !band.is_empty() && (band.start < start || band.end > end) {
        return Err(LineFault::Band);
    }
    Ok(start..end)
}

/// One built mask per `(n1, n2)` and acquired lines (the whole axis for most patterns).
type Cache = HashMap<(usize, usize, usize, usize), Arc<Built>>;

pub struct LoaderMask {
    pub acceleration: f64,
    pub center_fraction: f64,
    /// `line_axis == "y"`: lines index axis 1.
    pub rows: bool,
    pub pattern: Pattern,
    pub seed: u64,
    cache: Mutex<Cache>,
}

impl LoaderMask {
    pub fn new(acceleration: f64, cf: f64, rows: bool, pattern: Pattern, seed: u64) -> Self {
        Self {
            acceleration,
            center_fraction: cf,
            rows,
            pattern,
            seed,
            cache: Mutex::new(HashMap::new()),
        }
    }

    /// The `(n1, n2)` mask with every line acquired, built once per shape.
    pub fn get(&self, n1: usize, n2: usize) -> Result<Arc<Built>> {
        self.within(n1, n2, 0..if self.rows { n1 } else { n2 })
    }

    /// The `(n1, n2)` mask cut to the acquired lines `window`, built once per shape and window.
    pub fn within(&self, n1: usize, n2: usize, window: Range<usize>) -> Result<Arc<Built>> {
        let key = (n1, n2, window.start, window.end);
        if let Some(b) = self.lock()?.get(&key) {
            return Ok(b.clone());
        }
        let built = Arc::new(self.build(n1, n2, window)?);
        self.lock()?.insert(key, built.clone());
        Ok(built)
    }

    /// The band of fully sampled centre lines on `n` lines.
    pub fn band(&self, n: usize) -> Range<usize> {
        acs_lines(n, self.center_fraction, AcsRule::TruncSymmetric)
    }

    /// `{(n1, n2): shots}` of the SLE masks built so far.
    pub fn shots(&self) -> Result<Vec<((usize, usize), usize)>> {
        let cache = self.lock()?;
        let mut v: Vec<_> = cache.iter().map(|(k, b)| ((k.0, k.1), b.shots)).collect();
        v.sort();
        v.dedup();
        Ok(v)
    }

    fn lock(&self) -> Result<std::sync::MutexGuard<'_, Cache>> {
        self.cache
            .lock()
            .map_err(|_| Error::Runtime("the loader mask cache was poisoned".into()))
    }

    fn build(&self, n1: usize, n2: usize, window: Range<usize>) -> Result<Built> {
        let other = if self.rows { n2 } else { n1 };
        let (mut mask, shots) = loader::plane(
            self.pattern,
            (n1, n2),
            self.rows,
            self.center_fraction,
            self.acceleration,
            self.seed,
        )?;
        for (q, v) in mask.iter_mut().enumerate() {
            let line = if self.rows { q / n2 } else { q % n2 };
            *v *= u8::from(window.contains(&line));
        }
        let sum: f64 = mask.iter().map(|&v| f64::from(v)).sum();
        let mut bits = vec![0u8; mask.len().div_ceil(8)];
        for (q, &v) in mask.iter().enumerate() {
            bits[q / 8] |= u8::from(v != 0) << (q % 8);
        }
        Ok(Built {
            bits,
            realised: window.len() as f64 / (sum / other as f64).max(1.0),
            mask: mask.into_iter().map(f32::from).collect(),
            shots,
        })
    }
}
