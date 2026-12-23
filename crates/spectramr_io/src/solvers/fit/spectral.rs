//! The frequency search of multi-echo data: `s(t) = exp((i 2 pi f - R) t) B c`, `B` the columns
//! `1` (and the fat modulation `a`), by variable projection over a grid of `f` and `R`.

use super::*;
use std::f64::consts::TAU;

/// The most local maxima of the profile kept per voxel.
pub const KEEP: usize = 6;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Spectral {
    pub e: usize,
    pub coils: usize,
    pub h: usize,
    pub w: usize,
    /// Frequencies of the grid, over one period `[-half, half)`.
    pub grid: usize,
    /// Columns of `B`: 1, or 2 with the fat modulation.
    pub k: usize,
    /// Values of `R`.
    pub rates: usize,
    /// Candidates kept, at most [`KEEP`].
    pub keep: usize,
    /// Golden-section steps around the best grid frequency (`keep` 1).
    pub refine: u32,
    /// Gauss-Newton steps of [`Spectral::separate`], and whether they move `R`.
    pub newton: u32,
    pub fit_rate: bool,
}

impl Spectral {
    pub fn h_w(&self) -> usize {
        self.h * self.w
    }

    /// `f[keep], valid, rate[keep]`.
    pub fn planes(&self) -> usize {
        2 * self.keep + 1
    }

    /// `t[E]`, `half`, `R[rates]`, the rotors `(grid, E)`, the orthonormal bases `(rates, k, E)`
    /// and `a[E]`, complex numbers as two values.
    pub fn table_len(&self) -> usize {
        let (e, k) = (self.e, self.k);
        e + 1 + self.rates + 2 * e * (self.grid + self.rates * k + 1)
    }
}

/// The table of [`Spectral::table_len`] for echo times `t` (s), rates (1/s) and `a`.
pub fn tables(job: &Spectral, t: &[f64], rates: &[f64], a: &[[f64; 2]]) -> Vec<f64> {
    let mut sorted = t.to_vec();
    sorted.sort_by(f64::total_cmp);
    let gap = sorted
        .windows(2)
        .map(|w| w[1] - w[0])
        .filter(|&d| d > 0.0)
        .fold(f64::INFINITY, f64::min);
    let half = 0.5 / gap;
    let mut out = t.to_vec();
    out.push(half);
    out.extend(rates);
    for g in 0..job.grid {
        let f = -half + 2.0 * half * g as f64 / job.grid as f64;
        for &t in t {
            let (sin, cos) = (-TAU * f * t).sin_cos();
            out.extend([cos, sin]);
        }
    }
    for &rate in rates {
        // Gram-Schmidt of `exp(-R t)` times each column.
        let mut basis: Vec<Vec<[f64; 2]>> = Vec::with_capacity(job.k);
        for column in 0..job.k {
            let mut v: Vec<[f64; 2]> = (t.iter().zip(a))
                .map(|(t, a)| {
                    let d = (-rate * t).exp();
                    if column == 0 {
                        [d, 0.0]
                    } else {
                        [d * a[0], d * a[1]]
                    }
                })
                .collect();
            for q in &basis {
                let dot = q.iter().zip(&v).fold([0.0; 2], |s, (q, v)| {
                    [
                        s[0] + q[0] * v[0] + q[1] * v[1],
                        s[1] + q[0] * v[1] - q[1] * v[0],
                    ]
                });
                for (v, q) in v.iter_mut().zip(q) {
                    v[0] -= dot[0] * q[0] - dot[1] * q[1];
                    v[1] -= dot[0] * q[1] + dot[1] * q[0];
                }
            }
            let size = v
                .iter()
                .map(|v| v[0] * v[0] + v[1] * v[1])
                .sum::<f64>()
                .sqrt();
            let scale = if size > 0.0 { 1.0 / size } else { 0.0 };
            basis.push(v.iter().map(|v| [v[0] * scale, v[1] * scale]).collect());
        }
        out.extend(basis.iter().flatten().flatten());
    }
    out.extend(a.iter().flatten());
    out
}

/// What the multi-echo rows need from a backend beyond [`Ops`].
pub trait Search: Ops {
    /// The `keep` best local maxima of the profile of every voxel of `y`, `(items, E, C, h, w)`,
    /// as the planes of [`Spectral::planes`]; NaN where there is no such maximum.
    fn search(
        &self,
        job: &Spectral,
        table: &Self::Table,
        y: &Self::Vector,
        planes: &mut Self::Vector,
    ) -> Result<()>;
    /// `(f, rate)` of each voxel's first candidate.
    fn pick(&self, job: &Spectral, candidates: &Self::Vector, out: &mut Self::Vector)
    -> Result<()>;
    /// One Jacobi sweep: each voxel takes the candidate closest to its own frequency plus the
    /// median difference of its neighbours'. `cur` and `next` are `(f, rate)` planes.
    fn smooth(
        &self,
        job: &Spectral,
        table: &Self::Table,
        candidates: &Self::Vector,
        cur: &Self::Vector,
        next: &mut Self::Vector,
    ) -> Result<()>;
    /// Gauss-Newton on `(f, R)` from `start`, then the two columns' coefficients: the planes
    /// `water, fat, fat_fraction, b0, r2star, valid`.
    fn separate(
        &self,
        job: &Spectral,
        table: &Self::Table,
        start: &Self::Vector,
        y: &Self::Vector,
        planes: &mut Self::Vector,
    ) -> Result<()>;
}

impl Search for CpuSpace<'_> {
    fn search(
        &self,
        job: &Spectral,
        table: &Vec<f64>,
        y: &CpuVector,
        planes: &mut CpuVector,
    ) -> Result<()> {
        cpu_spectral::search(self, job, table, y.get(), planes.get_mut()?)
    }

    fn pick(&self, job: &Spectral, candidates: &CpuVector, out: &mut CpuVector) -> Result<()> {
        cpu_spectral::pick(self, job, candidates.get(), out.get_mut()?)
    }

    fn smooth(
        &self,
        job: &Spectral,
        table: &Vec<f64>,
        candidates: &CpuVector,
        cur: &CpuVector,
        next: &mut CpuVector,
    ) -> Result<()> {
        let data = (candidates.get(), cur.get());
        cpu_spectral::smooth(self, job, table, data, next.get_mut()?)
    }

    fn separate(
        &self,
        job: &Spectral,
        table: &Vec<f64>,
        start: &CpuVector,
        y: &CpuVector,
        planes: &mut CpuVector,
    ) -> Result<()> {
        let data = (start.get(), y.get());
        cpu_separate::separate(self, job, table, data, planes.get_mut()?)
    }
}
