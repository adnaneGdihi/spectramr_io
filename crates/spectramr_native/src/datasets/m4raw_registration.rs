//! Translation estimate of M4Raw repetitions when no shift store is declared (`_group_shifts`, the
//! estimator of `m4raw_registration.estimate_shift` and `group_shifts`).
//!
//! Per coil, the cross-power of two repetitions summed over the registration window is
//! inverse-transformed (centred, `kernels::fft`) in float32, its modulus summed over coils and
//! peaked on the integer grid; the peak is refined by a matrix DFT (`kernels::linalg::mix`) on a
//! grid `SHIFT_UPSAMPLE` times finer, in float64. Shifts are relative to the group's first repetition, in load order.
//!
//! [`ShiftMemo`] keeps each estimate for the life of one dataset (owner ruling 2026-12-06: in
//! memory, never on disk). Key: the route and the ordered paths of the repetitions that loaded (the
//! first is the reference, and a partial load changes it), checked against each file's
//! [`FileId`], so a rewritten file is estimated again. The precision plan and options are fixed per
//! dataset. A lookup and an insert lock the map; the estimate runs outside the lock, so threads
//! missing the same key at once each estimate (at most one estimate per such thread) and the first
//! insert wins; every result is the same bytes. An `Err` is not kept. Memory, unbounded by design
//! as the index it serves: entries (distinct loaded tuples, one per group and route unless reads
//! fail) x (N x (16 + 64 + 24 + path length) + 96) bytes for N repetitions. A pickled dataset
//! rebuilds empty; a forked child keeps the parent's entries, still valid for the same files.

use super::super::core::error::{Error, Result};
use super::super::core::read_cache::FileId;
use super::super::kernels::fft::{Dir, fft2c};
use super::super::kernels::linalg::mix::mix_threads;
use super::super::kernels::linalg::{Planes, PlanesMut};
use super::super::kernels::math::Real;
use super::super::kernels::math::elementwise::magnitude_threads;
use super::super::kernels::math::permute::permute_threads;
use super::super::kernels::shift::centred_freqs;
use num_complex::Complex;
use std::collections::HashMap;
use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};

/// Central slices a group's shifts are estimated on (`REGISTRATION_SLICES`).
pub const SLICES: usize = 4;
/// Sub-pixel grid of the refinement (`SHIFT_UPSAMPLE`): shifts land on `1/UPSAMPLE` px.
pub const UPSAMPLE: usize = 50;

/// `registration_window`: the central slices of an `s`-slice volume.
pub fn window(s: usize) -> std::ops::Range<usize> {
    let lo = s.saturating_sub(SLICES) / 2;
    lo..(s.min(lo + SLICES))
}

/// Per coil, `sum_s ref * conj(mov)` in float64, `(C, H, W)` of `(S, C, H, W)` volumes.
fn cross_power<T: Real>(
    r: &[Complex<T>],
    m: &[Complex<T>],
    [s, c, h, w]: [usize; 4],
) -> Vec<Complex<f64>> {
    let plane = c * h * w;
    let mut out = vec![Complex::new(0.0, 0.0); plane];
    for sl in 0..s {
        let base = sl * plane;
        for (o, (a, b)) in out
            .iter_mut()
            .zip(r[base..base + plane].iter().zip(&m[base..base + plane]))
        {
            let (a, b) = (
                Complex::new(a.re.to_f64(), a.im.to_f64()),
                Complex::new(b.re.to_f64(), b.im.to_f64()),
            );
            *o += a * b.conj();
        }
    }
    out
}

/// `estimate_shift` on a `(C, H, W)` cross-power: `(dy, dx)` of the moving volume.
fn peak(
    p: &[Complex<f64>],
    (c, h, w): (usize, usize, usize),
    threads: usize,
) -> Result<(f64, f64)> {
    // The coarse surface is float32 as the owner's `product.to(complex64)` is.
    let mut buf: Vec<Complex<f32>> = p
        .iter()
        .map(|z| Complex::new(z.re as f32, z.im as f32))
        .collect();
    fft2c(&mut buf, (h, w, 1), Dir::Inverse, threads)?;
    let mut modulus = vec![0f32; c * h * w];
    magnitude_threads(&buf, &mut modulus, threads)?;
    let mut surface = vec![0f32; h * w];
    for coil in modulus.chunks_exact(h * w) {
        for (acc, m) in surface.iter_mut().zip(coil) {
            *acc += *m;
        }
    }
    let (py, px) = first_max(&surface, w);
    let (coarse_y, coarse_x) = (py as f64 - (h / 2) as f64, px as f64 - (w / 2) as f64);
    let region = (3 * UPSAMPLE).div_ceil(2);
    let grid: Vec<f64> = (0..region)
        .map(|i| (i as f64 - (region / 2) as f64) / UPSAMPLE as f64)
        .collect();
    let (fy, fx) = (centred_freqs::<f64>(h), centred_freqs::<f64>(w));
    let ey = dft_rows(&grid, coarse_y, &fy);
    let ex = dft_rows(&grid, coarse_x, &fx);
    // `ey @ P` per coil, then `(ey @ P) @ ex^T` as `ex` mixing the transposed rows: `(C, s, r)`.
    let mut tmp = vec![Complex::new(0.0, 0.0); c * region * w];
    let x = Planes::Complex(p);
    mix_threads(
        &ey,
        false,
        x,
        (c, h, w),
        region,
        PlanesMut::Complex(&mut tmp),
        threads,
    )?;
    let mut tmp_t = vec![Complex::new(0.0, 0.0); tmp.len()];
    permute_threads(&tmp, &[c, region, w], &[0, 2, 1], &mut tmp_t, threads)?;
    let mut out = vec![Complex::new(0.0, 0.0); c * region * region];
    let x = Planes::Complex(&tmp_t[..]);
    let y = PlanesMut::Complex(&mut out);
    mix_threads(&ex, false, x, (c, w, region), region, y, threads)?;
    let mut fine = vec![0f64; region * region];
    for coil in out.chunks_exact(region * region) {
        for (s, row) in coil.chunks_exact(region).enumerate() {
            for (r, z) in row.iter().enumerate() {
                fine[r * region + s] += z.norm();
            }
        }
    }
    let (my, mx) = first_max(&fine, region);
    Ok((-(coarse_y + grid[my]), -(coarse_x + grid[mx])))
}

/// `exp(2 pi i (coarse + grid) f)` for every grid point and frequency, row-major `(region, n)`.
fn dft_rows(grid: &[f64], coarse: f64, f: &[f64]) -> Vec<Complex<f64>> {
    let mut out = Vec::with_capacity(grid.len() * f.len());
    for g in grid {
        for fk in f {
            let phi = 2.0 * std::f64::consts::PI * (coarse + g) * fk;
            out.push(Complex::new(phi.cos(), phi.sin()));
        }
    }
    out
}

/// First index of the maximum as `torch.argmax` returns it (a NaN wins), as `(row, col)` of width `w`.
fn first_max<T: Real>(v: &[T], w: usize) -> (usize, usize) {
    let mut best = 0;
    for (i, x) in v.iter().enumerate() {
        if x.is_nan() {
            best = i;
            break;
        }
        if *x > v[best] {
            best = i;
        }
    }
    (best / w, best % w)
}

/// Each volume's `(dy, dx)` against the first (`(0, 0)` for the first): `volumes` are the window
/// slices of one group's repetitions, each `(S, C, H, W)` in `shape`.
pub fn group_shifts<T: Real>(
    volumes: &[Vec<Complex<T>>],
    shape: [usize; 4],
    threads: usize,
) -> Result<Vec<(f64, f64)>> {
    let [s, c, h, w] = shape;
    let want = s * c * h * w;
    if volumes.is_empty() || volumes.iter().any(|v| v.len() != want) || s == 0 || h == 0 || w == 0 {
        return Err(Error::Value(format!(
            "[M4Raw] registration needs repetitions of one (S, C, H, W) = {shape:?} volume"
        )));
    }
    let mut out = vec![(0.0, 0.0)];
    for v in &volumes[1..] {
        let p = cross_power(&volumes[0], v, shape);
        out.push(peak(&p, (c, h, w), threads)?);
    }
    Ok(out)
}

/// The route (`true` for a slice entry) and the loaded repetitions' paths in load order.
type MemoKey = (bool, Vec<String>);
type Held = HashMap<MemoKey, (Vec<FileId>, Arc<[(f64, f64)]>)>;

/// One dataset's estimated shifts by loaded tuple; see the module doc.
#[derive(Default)]
pub struct ShiftMemo {
    held: Mutex<Held>,
    estimates: AtomicUsize,
}

impl ShiftMemo {
    fn lock(&self) -> Result<MutexGuard<'_, Held>> {
        self.held
            .lock()
            .map_err(|_| Error::Runtime("the M4Raw shift memo was poisoned".into()))
    }

    /// How many times `estimate` ran.
    pub fn estimates(&self) -> usize {
        self.estimates.load(Ordering::Relaxed)
    }

    /// The kept shifts of `paths`, else `estimate()` kept (unless a file cannot be stat'ed).
    pub fn get_or(
        &self,
        sliced: bool,
        paths: Vec<String>,
        estimate: impl FnOnce() -> Result<Vec<(f64, f64)>>,
    ) -> Result<Arc<[(f64, f64)]>> {
        let ids: Option<Vec<FileId>> = paths
            .iter()
            .map(|p| FileId::stat(Path::new(p)).ok())
            .collect();
        let key = (sliced, paths);
        if let Some(ids) = &ids
            && let Some((kept, s)) = self.lock()?.get(&key)
            && kept == ids
        {
            return Ok(s.clone());
        }
        self.estimates.fetch_add(1, Ordering::Relaxed);
        let s: Arc<[(f64, f64)]> = estimate()?.into();
        let Some(ids) = ids else {
            return Ok(s);
        };
        let mut g = self.lock()?;
        match g.get(&key) {
            Some((kept, first)) if *kept == ids => Ok(first.clone()),
            _ => {
                g.insert(key, (ids, s.clone()));
                Ok(s)
            }
        }
    }
}
