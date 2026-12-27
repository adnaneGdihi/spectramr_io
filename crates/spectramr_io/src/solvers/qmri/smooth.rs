//! What `ideal_smooth` needs from a backend: the data as a sum of cosines of the field, one per
//! echo spacing, and Newton-like steps on that sum plus a gradient penalty.
//!
//! With `P` the projection on water and fat, `|| (I - P) D(-f) s ||^2 = c - sum_l Re(g_l
//! exp(i w_l f))`, `w_l = 2 pi (t_j - t_k)` and `g_l = 2 sum conj(s_j) P_jk s_k` over the pairs
//! `j < k` of that spacing. `-|g| cos x` lies under the parabola of curvature `|g| sin(x) / x` that
//! touches it (Funai 2008), so minimising the parabolas never raises the sum.

use super::{cpu_smooth, cpu_smooth_maps};
use crate::core::error::{Error, Result};
use crate::solvers::fit;
use crate::solvers::space_cpu::{CpuScalars, CpuSpace, CpuVector};
use std::f64::consts::TAU;

/// Steps of the grid of the start per period of the largest lag, and the most of them.
const PER_PERIOD: f64 = 8.0;
const MAX_GRID: f64 = 4096.0;
/// A series `(items, e, h, w)` and its lags, with the table of [`Echoes::table_len`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Echoes {
    pub e: usize,
    pub h: usize,
    pub w: usize,
    /// `sum_e |s_e|^2` of noise: a voxel of the region has more.
    pub power_min: f64,
}

impl Echoes {
    /// The most echoes.
    pub const MAX: usize = 16;
    /// What the start pays to lie at the end of the range instead of 0, of the largest gain.
    pub const TOWARD_ZERO: f64 = 0.02;

    pub fn h_w(&self) -> usize {
        self.h * self.w
    }

    /// The pairs of echoes, the most different spacings.
    pub fn pairs(&self) -> usize {
        self.e * (self.e - 1) / 2
    }

    /// The number of lags; per lag `w_l` and `w_min^2 / w_l^2`; per pair `j`, `k`, its lag and
    /// `2 w_l^2 P_jk`.
    pub fn table_len(&self) -> usize {
        1 + 7 * self.pairs()
    }

    /// The table of [`Echoes::table_len`] and the frequencies of the start, 0 first, from the echo
    /// times (s) and the orthonormal columns `q` of water and fat.
    pub fn lags(&self, name: &str, t: &[f64], q: &[f64]) -> Result<(Vec<f64>, Vec<f64>)> {
        let e = self.e;
        let mut found: Vec<f64> = Vec::new();
        let mut pairs = Vec::with_capacity(5 * self.pairs());
        let longest = (t.iter()).fold(0.0, |m: f64, a| t.iter().fold(m, |m, b| m.max(a - b)));
        for j in 0..e {
            for k in j + 1..e {
                let lag = t[j] - t[k];
                let close = |l: &f64| (l - lag).abs() < 1e-6 * longest;
                let at = found.iter().position(close).unwrap_or_else(|| {
                    found.push(lag);
                    found.len() - 1
                });
                // P_jk = sum_c q_c[j] conj(q_c[k]).
                let p = (0..2).fold([0.0; 2], |p, c| {
                    let [a, b] = [j, k].map(|m| [q[2 * (c * e + m)], q[2 * (c * e + m) + 1]]);
                    [
                        p[0] + a[0] * b[0] + a[1] * b[1],
                        p[1] + a[1] * b[0] - a[0] * b[1],
                    ]
                });
                let w = TAU * found[at];
                pairs.extend([
                    j as f64,
                    k as f64,
                    at as f64,
                    2.0 * w * w * p[0],
                    2.0 * w * w * p[1],
                ]);
            }
        }
        let shortest = found.iter().fold(f64::MAX, |m, l| m.min(l.abs()));
        let steps = (0.5 * PER_PERIOD * longest / shortest).ceil();
        if shortest == 0.0 || steps > MAX_GRID / 2.0 {
            return Err(Error::Value(format!(
                "{name}: echo times must differ, and the closest two by at least 1/{} of the whole \
             range; got {t:?} s",
                MAX_GRID / PER_PERIOD
            )));
        }
        let mut table = vec![0.0; self.table_len()];
        table[0] = found.len() as f64;
        for (l, lag) in found.iter().enumerate() {
            table[1 + 2 * l] = TAU * lag;
            table[2 + 2 * l] = (shortest / lag).powi(2);
        }
        table[1 + 2 * self.pairs()..].copy_from_slice(&pairs);
        let step = 0.5 / shortest / steps;
        let grid = std::iter::once(0.0)
            .chain((1..=steps as usize).flat_map(|n| [n as f64 * step, -(n as f64) * step]));
        Ok((table, grid.collect()))
    }
}

/// What [`Smooth::surrogate`] writes into `rhs`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Part {
    /// Less the gradient, times the scaling of `curve`.
    Step = 0,
    /// The objective of each voxel, half of every pair's penalty.
    Value = 1,
}

pub trait Smooth: fit::Ops {
    /// `w_l^2 g_l` of the series `y / unit`, `(items, pairs, h, w)`, unused lags 0. In the region
    /// `field` is `0 + 1i` and `trust` an f64 1; both are 0 outside it, and `g` too.
    fn lag_sums(
        &self,
        job: &Echoes,
        table: &Self::Table,
        series: (&Self::Vector, &Self::Scalars),
        g: &mut Self::Vector,
        region: (&mut Self::Vector, &mut Self::Vector),
    ) -> Result<()>;
    /// The one frequency of `grid` for each tree of `forest` that fits its voxels best, a tie going
    /// to the first, as the real part of `field` in the region.
    fn start(
        &self,
        job: &Echoes,
        table: &Self::Table,
        grid: &[f64],
        data: (&Self::Vector, &Self::Vector),
        scratch: &mut [Self::Vector; 2],
        field: &mut Self::Vector,
    ) -> Result<()>;
    /// The parabolas at `field` with the penalty `lam / 2 sum (f_v - f_u)^2` over neighbours of the
    /// region: `curve = (K, S)`, `K` the data's curvature and `S^2` the inverse of the whole
    /// diagonal, 0 outside the region. `out` is `(curve, rhs)`.
    fn surrogate(
        &self,
        part: Part,
        job: &Echoes,
        table: &Self::Table,
        lam: f64,
        data: (&Self::Vector, &Self::Vector),
        out: (&mut Self::Vector, &mut Self::Vector),
    ) -> Result<()>;
    /// `out = S (K + lam L) S x`, `L` the Laplacian of the region.
    fn curvature(
        &self,
        job: &Echoes,
        lam: f64,
        curve: &Self::Vector,
        x: &Self::Vector,
        out: &mut Self::Vector,
    ) -> Result<()>;
    /// `field += S x`.
    fn advance(
        &self,
        curve: &Self::Vector,
        x: &Self::Vector,
        field: &mut Self::Vector,
    ) -> Result<()>;
    /// The start of [`fit::Search::separate`]: `field`, NaN outside the region, and rate 0.
    fn guess(&self, h_w: usize, field: &Self::Vector, start: &mut Self::Vector) -> Result<()>;
    /// What the maps of [`fit::Search::separate`] leave of the series: the root of the sum of
    /// squares, NaN where a voxel is not valid. A voxel whose field moved further from the start
    /// than `limits[0]` Hz, or whose rate is above `limits[1]` 1/ms, ran off and is made invalid.
    /// `model` is `separate`'s table, `data` `(series, start)` and `out` `(maps, residual)`.
    fn settle(
        &self,
        job: &Echoes,
        model: &Self::Table,
        limits: [f64; 2],
        data: (&Self::Vector, &Self::Vector),
        out: (&mut Self::Vector, &mut Self::Vector),
    ) -> Result<()>;
}

impl Smooth for CpuSpace<'_> {
    fn lag_sums(
        &self,
        job: &Echoes,
        table: &Vec<f64>,
        (y, unit): (&CpuVector, &CpuScalars),
        g: &mut CpuVector,
        (field, trust): (&mut CpuVector, &mut CpuVector),
    ) -> Result<()> {
        let region = (field.get_mut()?, trust.get_mut()?);
        cpu_smooth::lag_sums(
            self,
            job,
            table,
            (y.get(), &unit.get()),
            g.get_mut()?,
            region,
        )
    }

    fn start(
        &self,
        job: &Echoes,
        table: &Vec<f64>,
        grid: &[f64],
        (g, forest): (&CpuVector, &CpuVector),
        _: &mut [Self::Vector; 2],
        field: &mut CpuVector,
    ) -> Result<()> {
        cpu_smooth::start(
            self,
            job,
            table,
            grid,
            (g.get(), forest.get()),
            field.get_mut()?,
        )
    }

    fn surrogate(
        &self,
        part: Part,
        job: &Echoes,
        table: &Vec<f64>,
        lam: f64,
        (g, field): (&CpuVector, &CpuVector),
        (curve, rhs): (&mut CpuVector, &mut CpuVector),
    ) -> Result<()> {
        let out = (curve.get_mut()?, rhs.get_mut()?);
        cpu_smooth::surrogate(self, part, job, table, lam, (g.get(), field.get()), out)
    }

    fn curvature(
        &self,
        job: &Echoes,
        lam: f64,
        curve: &CpuVector,
        x: &CpuVector,
        out: &mut CpuVector,
    ) -> Result<()> {
        cpu_smooth::curvature(self, job, lam, (curve.get(), x.get()), out.get_mut()?)
    }

    fn advance(&self, curve: &CpuVector, x: &CpuVector, field: &mut CpuVector) -> Result<()> {
        cpu_smooth::advance(self, (curve.get(), x.get()), field.get_mut()?)
    }

    fn guess(&self, h_w: usize, field: &CpuVector, start: &mut CpuVector) -> Result<()> {
        cpu_smooth_maps::guess(self, h_w, field.get(), start.get_mut()?)
    }

    fn settle(
        &self,
        job: &Echoes,
        model: &Vec<f64>,
        limits: [f64; 2],
        (y, start): (&CpuVector, &CpuVector),
        (maps, out): (&mut CpuVector, &mut CpuVector),
    ) -> Result<()> {
        let model = (&model[..job.e], &model[model.len() - 2 * job.e..]);
        let (data, out) = ((y.get(), start.get()), (maps.get_mut()?, out.get_mut()?));
        cpu_smooth_maps::settle(self, job, model, limits, data, out)
    }
}
