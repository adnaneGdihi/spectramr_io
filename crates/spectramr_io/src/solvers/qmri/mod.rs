//! Lane: quantitative MRI beyond the `fit` engines: reconstruction with the signal model in the
//! loop (BLIP), transmit-field (B1) mapping, MP2RAGE T1, DESPOT2,
//! model-based T1 from k-space, two-point Dixon and water-fat with a smooth field. A failed voxel is
//! NaN with `valid` 0.

use super::fit::{self, Match};
use super::space::C32;
use super::space_cpu::CpuSpace;
use crate::core::error::Result;

mod b1;
mod b1_afi;
mod b1_bloch_siegert;
mod b1_dam;
mod blip;
mod bssfp;
mod bssfp_planet;
mod cpu;
mod cpu_bssfp;
mod cpu_dixon;
mod cpu_dixon_regions;
mod cpu_siegert;
mod cpu_smooth;
mod cpu_smooth_maps;
mod despot2;
mod dixon_two_point;
mod ideal_smooth;
mod irgnm_t1;
mod look_locker;
mod maps;
mod smooth;
mod t1_mp2rage;

pub use bssfp::{Bssfp, Cycles};
pub use maps::{Dixon, Maps, Near, Siegert};
pub use smooth::{Echoes, Part, Smooth};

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

/// The line fit of [`Ops::despot2`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Despot {
    pub h_w: usize,
    /// Flip angles, at most 64.
    pub frames: usize,
    /// ms.
    pub tr: f64,
    /// The T2 a voxel may have, ms.
    pub t2: [f64; 2],
    /// Of the relative residual, squared.
    pub limit: f64,
    /// A voxel needs `sum_a s^2` above this, the noise test.
    pub power_min: f64,
}

/// The planes `mss, m0, r` of an item and its series `(T, h, w)`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LookLocker {
    pub h_w: usize,
    pub frames: usize,
}

/// The largest relaxation rate the model takes, 1/s.
pub const RATE_MAX: f32 = 20.0;

/// Which of the model and its derivatives [`Ops::look_locker`] computes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LlPart {
    /// `e^{-t r}` of the point for every frame, which the other parts read; no input.
    Decay,
    /// The series of the point; the input is not read.
    Series,
    /// The Jacobian times three planes.
    Jvp,
    /// The adjoint Jacobian of a series.
    Adjoint,
}

/// The maps of [`Ops::look_locker_maps`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LlMaps {
    pub h_w: usize,
    pub coils: usize,
    pub map_items: usize,
    pub map_frames: usize,
    /// The T1 a voxel may have, ms.
    pub t1: [f64; 2],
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
    /// Writes the planes `t2, m0, residual, valid` of the series `y`, `(items, E, h, w)`; `table`
    /// holds the `E` flip angles in radians, `t1` and `b1` one plane per item or one shared.
    fn despot2(
        &self,
        job: &Despot,
        table: &Self::Table,
        maps: (&Self::Weights, Option<&Self::Weights>),
        y: &Self::Vector,
        planes: &mut Self::Vector,
    ) -> Result<()>;
    /// The Look-Locker model at `point`, planes `(items, 3, h, w)`; `table` holds the times in s
    /// and `decay` [`LlPart::Decay`]'s series of that point.
    fn look_locker(
        &self,
        part: LlPart,
        job: &LookLocker,
        table: &Self::Table,
        point: (&Self::Vector, Option<&Self::Vector>),
        x: &Self::Vector,
        out: &mut Self::Vector,
    ) -> Result<()>;
    /// Writes the planes `t1, m0, mss, valid` at `point`; `scales` are what to multiply the
    /// amplitudes by and the least energy of a voxel, per item.
    fn look_locker_maps(
        &self,
        job: &LlMaps,
        table: &Self::Table,
        point: &Self::Vector,
        maps: &Self::Vector,
        scales: (&Self::Scalars, &Self::Scalars),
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

    fn despot2(
        &self,
        job: &Despot,
        table: &Vec<f64>,
        (t1, b1): (&Self::Weights, Option<&Self::Weights>),
        y: &Self::Vector,
        planes: &mut Self::Vector,
    ) -> Result<()> {
        let maps = (t1.get(), b1.map(|b| b.get()));
        cpu::despot2(self, job, table, maps, y.get(), planes.get_mut()?)
    }

    fn look_locker(
        &self,
        part: LlPart,
        job: &LookLocker,
        table: &Vec<f64>,
        (point, decay): (&Self::Vector, Option<&Self::Vector>),
        x: &Self::Vector,
        out: &mut Self::Vector,
    ) -> Result<()> {
        let vectors = (point.get(), decay.map(|d| d.get()), x.get());
        look_locker::model(self, part, job, table, vectors, out.get_mut()?)
    }

    fn look_locker_maps(
        &self,
        job: &LlMaps,
        table: &Vec<f64>,
        point: &Self::Vector,
        maps: &Self::Vector,
        (back, energy): (&Self::Scalars, &Self::Scalars),
        planes: &mut Self::Vector,
    ) -> Result<()> {
        let (back, energy) = (back.get(), energy.get());
        let scales = (&back[..], &energy[..]);
        let maps = maps.get();
        look_locker::maps(
            self,
            job,
            table,
            point.get(),
            maps,
            scales,
            planes.get_mut()?,
        )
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

super::methods::methods! {blip, b1_dam, b1_afi, t1_mp2rage, despot2, irgnm_t1, dixon_two_point, b1_bloch_siegert, bssfp_planet, ideal_smooth}

#[cfg(test)]
mod tests;
#[cfg(test)]
mod tests_bssfp;
#[cfg(test)]
mod tests_maps;
#[cfg(test)]
mod tests_smooth;
