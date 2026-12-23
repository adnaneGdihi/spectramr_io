//! Lane: quantitative MRI beyond the `fit` engines: reconstruction with the signal model in the
//! loop (BLIP), transmit-field (B1) mapping and MP2RAGE T1. A failed voxel is NaN with `valid` 0.

use super::fit::{self, Match};
use super::methods::{Record, Stat};
use super::space::{C32, Op, num, per};
use super::space_cpu::CpuSpace;
use crate::core::error::Result;

mod b1;
mod b1_afi;
mod b1_dam;
mod blip;
mod cpu;
mod t1_mp2rage;

/// `E > energy_min` and `match >= match_min` make a voxel of [`Ops::detect`] valid.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Detect {
    pub frames: usize,
    pub h_w: usize,
    /// Coils of the maps, 0 without maps.
    pub coils: usize,
    /// The `(items, frames)` the maps are given for.
    pub maps: (usize, usize),
    pub columns: usize,
    pub match_min: f64,
}

/// The closed forms of [`Ops::flip_angle`] from two magnitude images `s1, s2`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Angle {
    pub h_w: usize,
    /// `TR2 / TR1` of the AFI sequence; 0 selects the double-angle form.
    pub ratio: f64,
    /// The nominal flip angle, degrees.
    pub nominal: f64,
    /// A voxel needs `s1^2 > power_min`, the noise test.
    pub power_min: f64,
}

/// The table lookup of [`Ops::lookup_uni`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Lookup {
    pub h_w: usize,
    /// Length of the descending `uni` column, a power of two; `t1` follows it.
    pub entries: usize,
    /// A voxel needs `|s1|^2 + |s2|^2` above this, the noise test.
    pub power_min: f64,
}

/// Records the share of voxels set in the `valid` plane of every item.
fn record_valid<S: Ops>(s: &S, valid: &S::Vector, h_w: usize, rec: &Record<S>) -> Result<()> {
    let share = rec.at(Stat::ValidShare);
    s.dot(valid, valid, share)?;
    s.map(Op::Div, per(share), num(h_w as f64), share)
}

/// What this lane needs from a backend beyond [`fit::Ops`].
pub trait Ops: fit::Ops {
    /// What repeated matching against one dictionary holds: every atom conjugated with its
    /// inverse norm, prepared once in setup.
    type Projector;
    fn atom_projector(&self, job: &Match, dictionary: &Self::Vector) -> Result<Self::Projector>;
    /// [`fit::Ops::dict_match`] into buffers already held: no allocation and no host read.
    fn project_atoms(
        &self,
        held: &Self::Projector,
        job: &Match,
        atoms: (&Self::Vector, &Self::Weights),
        y: &Self::Vector,
        planes: &mut Self::Vector,
    ) -> Result<()>;
    /// `x[t, v] = m0[v] D[n[v], t]` from the planes `n, m0, _, valid` of a match against a table
    /// of atom indices; 0 where the voxel has no match.
    fn synthesize(
        &self,
        h_w: usize,
        dictionary: &Self::Vector,
        planes: &Self::Vector,
        x: &mut Self::Vector,
    ) -> Result<()>;
    /// Writes the planes `b1, flip angle (degrees), valid` of the images `y`, `(items, 2, h, w)`.
    fn flip_angle(&self, job: &Angle, y: &Self::Vector, planes: &mut Self::Vector) -> Result<()>;
    /// Writes the planes `t1, uni, valid` of the image pairs `y`, `(items, 2, h, w)`.
    fn lookup_uni(
        &self,
        job: &Lookup,
        table: &Self::Table,
        y: &Self::Vector,
        planes: &mut Self::Vector,
    ) -> Result<()>;
    /// Holds the planes `q params, m0, match, valid, kept` of the match of `x` against what was
    /// measured: with `E = sum_t ||S_t||^2 |x_t|^2` and `match = |<x, z>| / (||x|| ||z||)`, a voxel
    /// keeps `valid` only if `E > energy_min` (per item) and `match >= match_min`; else every map
    /// but `match` is NaN. `match` is written for every voxel (NaN for a silent one).
    fn detect(
        &self,
        job: &Detect,
        x: &Self::Vector,
        z: &Self::Vector,
        maps: Option<&Self::Vector>,
        energy_min: &Self::Scalars,
        planes: &mut Self::Vector,
    ) -> Result<()>;
}

impl Ops for CpuSpace<'_> {
    type Projector = fit::Held;

    fn atom_projector(&self, job: &Match, dictionary: &Self::Vector) -> Result<fit::Held> {
        fit::match_prepare(self, job, dictionary.get())
    }

    fn project_atoms(
        &self,
        held: &fit::Held,
        job: &Match,
        (dictionary, table): (&Self::Vector, &Self::Weights),
        y: &Self::Vector,
        planes: &mut Self::Vector,
    ) -> Result<()> {
        let atoms = (dictionary.get(), table.get());
        fit::match_held(self, job, atoms, y.get(), planes.get_mut()?, Some(held))
    }

    fn synthesize(
        &self,
        h_w: usize,
        dictionary: &Self::Vector,
        planes: &Self::Vector,
        x: &mut Self::Vector,
    ) -> Result<()> {
        cpu::synthesize(self, h_w, dictionary.get(), planes.get(), x.get_mut()?)
    }

    fn flip_angle(&self, job: &Angle, y: &Self::Vector, planes: &mut Self::Vector) -> Result<()> {
        cpu::flip_angle(self, job, y.get(), planes.get_mut()?)
    }

    fn lookup_uni(
        &self,
        job: &Lookup,
        table: &Vec<f64>,
        y: &Self::Vector,
        planes: &mut Self::Vector,
    ) -> Result<()> {
        cpu::lookup_uni(self, job, table, y.get(), planes.get_mut()?)
    }

    fn detect(
        &self,
        job: &Detect,
        x: &Self::Vector,
        z: &Self::Vector,
        maps: Option<&Self::Vector>,
        energy_min: &Self::Scalars,
        planes: &mut Self::Vector,
    ) -> Result<()> {
        let min = energy_min.get();
        let maps: Option<&[C32]> = maps.map(|m| m.get());
        cpu::detect(self, job, (x.get(), z.get()), maps, &min, planes.get_mut()?)
    }
}

super::methods::methods! {blip, b1_dam, b1_afi, t1_mp2rage}

#[cfg(test)]
mod tests;
