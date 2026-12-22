//! The per-trajectory part of the NUFFT, computed once and shared by every image, coil and
//! iteration: each sample's first grid cell and its `J` window weights per axis, the samples
//! bucketed by first grid row (for the adjoint's banded scatter), and the two apodisations.

use super::super::super::core::error::{Error, Result};
use super::super::super::core::scoped_par::{map_runs, threads_for};
use super::window::Window;

/// Samples per unit of the parallel tap build.
const TAP_CHUNK: usize = 4096;

type Taps = (Vec<[u32; 2]>, Vec<f32>, Vec<f32>);

/// Largest window the kernels take (taps are held in fixed arrays).
pub const MAX_WIDTH: usize = 16;

/// `|k|` past `pi` by more than this many float32 ulps of `pi` is refused: the owners' radial and
/// spiral ends are `0.5 * 2 * float32(pi)`, a hair above `pi`.
const EDGE_ULPS: f64 = 8.0;

/// The largest `|k|` a plan takes, on every backend.
pub(crate) fn edge_bound() -> f64 {
    f64::from(std::f32::consts::PI) * (1.0 + EDGE_ULPS * f64::from(f32::EPSILON))
}

/// The geometry: image `(N0, N1)`, oversampled grid `(K0, K1)` and window.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Geometry {
    pub image: (usize, usize),
    pub grid: (usize, usize),
    pub window: Window,
}

impl Geometry {
    /// The owners' `torchkbnufft` defaults: grid `2 N`, `J = 6`, `kbwidth = 2.34`, order 0.
    pub fn owner_default(n0: usize, n1: usize) -> Result<Self> {
        let g = |n: usize| {
            n.checked_mul(2)
                .ok_or_else(|| Error::Value(format!("NUFFT image side {n} overflows")))
        };
        Self::new((n0, n1), (g(n0)?, g(n1)?), Window::kaiser_bessel(6, 2.34))
    }

    pub fn new(image: (usize, usize), grid: (usize, usize), window: Window) -> Result<Self> {
        let j = window.width;
        if !(1..=MAX_WIDTH).contains(&j) {
            return Err(Error::Value(format!(
                "NUFFT window width {j} is outside [1, {MAX_WIDTH}]"
            )));
        }
        if image.0 == 0 || image.1 == 0 || grid.0 < image.0 || grid.1 < image.1 {
            return Err(Error::Value(format!(
                "NUFFT image {image:?} must be non-empty and fit its grid {grid:?}"
            )));
        }
        if grid.0 < j || grid.1 < j {
            return Err(Error::Value(format!(
                "NUFFT grid {grid:?} is narrower than the window ({j} cells)"
            )));
        }
        let cells = grid.0.checked_mul(grid.1).and_then(|c| c.checked_mul(16));
        if cells.is_none() || grid.0 > u32::MAX as usize || grid.1 > u32::MAX as usize {
            return Err(Error::Value(format!("NUFFT grid {grid:?} overflows")));
        }
        Ok(Geometry {
            image,
            grid,
            window,
        })
    }

    /// Refuses the trajectory values [`Plan::new`] refuses, for a plan built elsewhere (CUDA).
    pub fn check_angles(k: &[f32]) -> Result<()> {
        k.iter().try_for_each(|&v| check_angle(v).map(drop))
    }

    pub fn grid_len(&self) -> usize {
        self.grid.0 * self.grid.1
    }

    pub fn image_len(&self) -> usize {
        self.image.0 * self.image.1
    }
}

/// A trajectory's taps on a [`Geometry`].
pub struct Plan {
    pub geo: Geometry,
    /// First grid cell `(row, col)` of each sample, wrapped into the grid.
    pub(super) base: Vec<[u32; 2]>,
    /// `J` weights per sample on axis 0, then on axis 1.
    pub(super) w0: Vec<f32>,
    pub(super) w1: Vec<f32>,
    /// Sample indices by first row (stable), and each row's start in it (`K0 + 1` entries).
    pub(super) order: Vec<u32>,
    pub(super) row_start: Vec<u32>,
    pub(super) apod0: Vec<f32>,
    pub(super) apod1: Vec<f32>,
}

/// One coordinate `k` (radians per voxel) as `f64`, refused outside `[-pi, pi]`.
fn check_angle(k: f32) -> Result<f64> {
    let bound = edge_bound();
    let kv = f64::from(k);
    if !kv.is_finite() || kv.abs() > bound {
        return Err(Error::Value(format!(
            "NUFFT trajectory value {k} is not a finite angle in [-pi, pi] (radians per voxel)"
        )));
    }
    Ok(kv)
}

/// First cell and weights of one coordinate `k` on a `big_k` grid.
fn taps(k: f32, big_k: usize, win: &Window, w: &mut [f32]) -> Result<u32> {
    let kv = check_angle(k)?;
    let u = kv * big_k as f64 / std::f64::consts::TAU;
    let first = (u - win.width as f64 / 2.0).floor() + 1.0;
    for (t, wt) in w.iter_mut().enumerate() {
        *wt = win.at(u - (first + t as f64)) as f32;
    }
    Ok((first as i64).rem_euclid(big_k as i64) as u32)
}

impl Plan {
    /// The taps of the `(2, M)` trajectory `k0` (axis 0), `k1` (axis 1), in radians per voxel.
    /// Built on up to `threads` threads; the taps do not depend on the count.
    pub fn new(geo: Geometry, k0: &[f32], k1: &[f32], threads: usize) -> Result<Self> {
        if k0.len() != k1.len() {
            return Err(Error::Value(format!(
                "NUFFT trajectory rows differ: {} and {} samples",
                k0.len(),
                k1.len()
            )));
        }
        let m = k0.len();
        let j = geo.window.width;
        if m > u32::MAX as usize || m.checked_mul(2 * j * 4).is_none() {
            return Err(Error::Value(format!(
                "NUFFT trajectory of {m} samples overflows"
            )));
        }
        // Taps per fixed chunk of samples, chunks split over threads and joined in order.
        let starts: Vec<usize> = (0..m).step_by(TAP_CHUNK).collect();
        let t = threads_for(m * 8 * j * 30, threads);
        let runs = map_runs(&starts, t, |run| -> Result<Taps> {
            let (mut base, mut w0, mut w1) = (Vec::new(), Vec::new(), Vec::new());
            for &s in run {
                for i in s..(s + TAP_CHUNK).min(m) {
                    let at = w0.len();
                    w0.resize(at + j, 0.0);
                    w1.resize(at + j, 0.0);
                    let r = taps(k0[i], geo.grid.0, &geo.window, &mut w0[at..])?;
                    let c = taps(k1[i], geo.grid.1, &geo.window, &mut w1[at..])?;
                    base.push([r, c]);
                }
            }
            Ok((base, w0, w1))
        });
        let (mut base, mut w0, mut w1) = (Vec::with_capacity(m), Vec::new(), Vec::new());
        w0.reserve_exact(m * j);
        w1.reserve_exact(m * j);
        for run in runs {
            let (b, a, c) = run?;
            base.extend(b);
            w0.extend(a);
            w1.extend(c);
        }
        let mut row_start = vec![0u32; geo.grid.0 + 1];
        for b in &base {
            row_start[b[0] as usize + 1] += 1;
        }
        for r in 0..geo.grid.0 {
            row_start[r + 1] += row_start[r];
        }
        let mut fill = row_start.clone();
        let mut order = vec![0u32; m];
        for (i, b) in base.iter().enumerate() {
            let slot = &mut fill[b[0] as usize];
            order[*slot as usize] = i as u32;
            *slot += 1;
        }
        Ok(Plan {
            apod0: geo.window.apodisation(geo.image.0, geo.grid.0),
            apod1: geo.window.apodisation(geo.image.1, geo.grid.1),
            geo,
            base,
            w0,
            w1,
            order,
            row_start,
        })
    }

    pub fn samples(&self) -> usize {
        self.base.len()
    }

    /// Bytes the plan holds (the peak-memory formula's plan term).
    pub fn bytes(&self) -> usize {
        let m = self.samples();
        let (n0, n1) = self.geo.image;
        m * (8 + 8 * self.geo.window.width + 4) + 4 * (self.geo.grid.0 + 1 + n0 + n1)
    }
}
