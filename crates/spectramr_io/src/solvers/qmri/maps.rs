//! What the maps from phases need from a backend beyond [`super::Ops`]: the two-point Dixon
//! steps and the Bloch-Siegert phase.

use super::{cpu_dixon, cpu_siegert};
use crate::core::error::Result;
use crate::solvers::fit;
use crate::solvers::space_cpu::{CpuSpace, CpuVector};

/// Two echoes `(items, 2, h, w)`, with the table of [`Dixon::TABLE`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Dixon {
    pub h: usize,
    pub w: usize,
    /// `|s1|^2 + |s2|^2` of noise: a voxel needs more.
    pub power_min: f64,
    /// Of the squared distance of a voxel's phasor from its neighbourhood's.
    pub limit: f64,
}

impl Dixon {
    /// The fat modulations `c1, c2` (re, im), the gains of the echoes and `1 / (2 pi dt)`, Hz.
    pub const TABLE: usize = 7;
    /// `water, fat, fat_fraction, b0, valid`.
    pub const PLANES: usize = 5;
}

/// The phase between two images `(items, 2, C, h, w)`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Siegert {
    pub h_w: usize,
    pub coils: usize,
    /// rad/G^2.
    pub k_bs: f64,
    /// G.
    pub nominal: f64,
    /// The largest phase of the branch, rad.
    pub phase_max: f64,
    /// The power of noise of one image over its coils: each image needs more.
    pub power_min: f64,
    /// `k^2 sigma^2`: the phase must lie `k` of its standard deviations inside `(0, 2 pi)`.
    pub spread: f64,
}

pub trait Maps: fit::Ops {
    /// The two phasors `S2 conj(S1)` can have, each times the voxel's weight, `(items, 2, h, w)`,
    /// and the one closer to phase 0, `(items, h, w)`.
    fn dixon_phasors(
        &self,
        job: &Dixon,
        table: &Self::Table,
        y: &Self::Vector,
        both: &mut Self::Vector,
        chosen: &mut Self::Vector,
    ) -> Result<()>;
    /// The sums of `x`, `(items, h, w)`, over `2 r + 1` pixels of each row, 0 outside it.
    fn row_sums(
        &self,
        plane: (usize, usize),
        r: usize,
        x: &Self::Vector,
        out: &mut Self::Vector,
    ) -> Result<()>;
    /// Each voxel's phasor closest to the sum of `rows` over `2 r + 1` pixels of its column.
    fn dixon_choose(
        &self,
        plane: (usize, usize),
        r: usize,
        both: &Self::Vector,
        rows: &Self::Vector,
        chosen: &mut Self::Vector,
    ) -> Result<()>;
    /// Water and fat with the phasor of the column sums of `rows`: the planes of
    /// [`Dixon::PLANES`].
    fn dixon_separate(
        &self,
        job: &Dixon,
        table: &Self::Table,
        r: usize,
        data: (&Self::Vector, &Self::Vector, &Self::Vector),
        planes: &mut Self::Vector,
    ) -> Result<()>;
    /// The planes `b1, b1_peak, phase, valid`.
    fn bloch_siegert(
        &self,
        job: &Siegert,
        y: &Self::Vector,
        planes: &mut Self::Vector,
    ) -> Result<()>;
}

impl Maps for CpuSpace<'_> {
    fn dixon_phasors(
        &self,
        job: &Dixon,
        table: &Vec<f64>,
        y: &CpuVector,
        both: &mut CpuVector,
        chosen: &mut CpuVector,
    ) -> Result<()> {
        let out = (both.get_mut()?, chosen.get_mut()?);
        cpu_dixon::phasors(self, job, table, y.get(), out)
    }

    fn row_sums(
        &self,
        plane: (usize, usize),
        r: usize,
        x: &CpuVector,
        out: &mut CpuVector,
    ) -> Result<()> {
        cpu_dixon::row_sums(self, plane, r, x.get(), out.get_mut()?)
    }

    fn dixon_choose(
        &self,
        plane: (usize, usize),
        r: usize,
        both: &CpuVector,
        rows: &CpuVector,
        chosen: &mut CpuVector,
    ) -> Result<()> {
        cpu_dixon::choose(self, plane, r, (both.get(), rows.get()), chosen.get_mut()?)
    }

    fn dixon_separate(
        &self,
        job: &Dixon,
        table: &Vec<f64>,
        r: usize,
        (y, chosen, rows): (&CpuVector, &CpuVector, &CpuVector),
        planes: &mut CpuVector,
    ) -> Result<()> {
        let data = (y.get(), chosen.get(), rows.get());
        cpu_dixon::separate(self, job, table, r, data, planes.get_mut()?)
    }

    fn bloch_siegert(&self, job: &Siegert, y: &CpuVector, planes: &mut CpuVector) -> Result<()> {
        cpu_siegert::run(self, job, y.get(), planes.get_mut()?)
    }
}
