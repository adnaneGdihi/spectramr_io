//! What the maps from phases need from a backend beyond [`super::Ops`]: the two-point Dixon
//! steps and the Bloch-Siegert phase.

use super::{cpu_dixon, cpu_dixon_regions, cpu_siegert};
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
    /// The size of a phasor, `|s1 s2|` over noise, at which half of it is trusted.
    pub const NOISE: f64 = 2.0;
    /// Two voxels join when one choice brings their phasors closer than the other by this, of 2.
    pub const JOIN: f64 = 0.5;
    /// The part of the votes that decides a region.
    pub const LEAD: f64 = 0.05;
}

/// The neighbourhood a region is compared with: sums over `2 r + 1` pixels of each row of the
/// chosen phasors and of the size of every phasor.
pub struct Near<'a, V: ?Sized> {
    pub r: usize,
    pub rows: &'a V,
    pub totals: &'a V,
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
    /// and the weight, `(items, h, w)`.
    fn dixon_phasors(
        &self,
        job: &Dixon,
        table: &Self::Table,
        y: &Self::Vector,
        both: &mut Self::Vector,
        sizes: &mut Self::Vector,
    ) -> Result<()>;
    /// The region of each voxel, `(items, h, w)`: one choice between the candidates of one voxel
    /// settles those of its region.
    fn dixon_regions(
        &self,
        plane: (usize, usize),
        both: &Self::Vector,
        scratch: &mut [Self::Vector; 2],
        regions: &mut Self::Vector,
    ) -> Result<()>;
    /// The phasors of the choice of each region that lies closer to those of `near`, or without
    /// one to phase 0; 0 where the two lie equally far.
    fn dixon_decide(
        &self,
        plane: (usize, usize),
        near: Option<Near<Self::Vector>>,
        data: (&Self::Vector, &Self::Vector),
        scratch: &mut [Self::Vector; 2],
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
    /// Each voxel's phasor closest to the sum of `rows` over `2 r + 1` pixels of its column, 0
    /// where that is 0.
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
        sizes: &mut CpuVector,
    ) -> Result<()> {
        let out = (both.get_mut()?, sizes.get_mut()?);
        cpu_dixon::phasors(self, job, table, y.get(), out)
    }

    fn dixon_regions(
        &self,
        plane: (usize, usize),
        both: &CpuVector,
        _: &mut [Self::Vector; 2],
        regions: &mut CpuVector,
    ) -> Result<()> {
        cpu_dixon_regions::regions(self, plane, both.get(), regions.get_mut()?)
    }

    fn dixon_decide(
        &self,
        plane: (usize, usize),
        near: Option<Near<Self::Vector>>,
        (both, regions): (&CpuVector, &CpuVector),
        _: &mut [Self::Vector; 2],
        chosen: &mut CpuVector,
    ) -> Result<()> {
        let near = near.map(|n| Near {
            r: n.r,
            rows: n.rows.get(),
            totals: n.totals.get(),
        });
        let data = (both.get(), regions.get());
        cpu_dixon_regions::decide(self, plane, near, data, chosen.get_mut()?)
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
