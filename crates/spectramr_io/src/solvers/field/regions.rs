//! What connected regions need from a backend: how far to trust each voxel, the maximum spanning
//! forest of its neighbours ([`crate::solvers::forest`]) and the unwrapped phase along it.

use super::{Dims, cpu_regions};
use crate::core::error::Result;
use crate::solvers::space::{Lead, Space};
use crate::solvers::space_cpu::{CpuSpace, CpuVector, CpuWeights};

/// The reliability of a voxel.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum Trust {
    /// `1 / D`, `D` the root mean square of the wrapped second differences through the voxel along
    /// every line of its 3 x 3 (x 3) block that lies in the region; `1 / 2 pi` where none does.
    SecondDifference = 0,
    Magnitude = 1,
}

pub trait Regions: Space {
    /// The reliability of every voxel, an f64 held in each complex64 element of `trust`: 0 where
    /// `z` or the weights are 0, above 0 elsewhere. `phi` is [`super::Ops::wrapped_arg`]'s and
    /// becomes NaN where the reliability is 0, so that [`super::Ops::residues`] counts no face there.
    fn trust(
        &self,
        dims: Dims,
        rule: Trust,
        data: (&Self::Vector, &mut Self::Vector),
        root: (&Self::Weights, Lead),
        trust: &mut Self::Vector,
    ) -> Result<()>;
    /// The root of every voxel and its whole turns less the root's, along the maximum spanning
    /// forest of the axis neighbours whose `trust` is above 0, a pair as strong as its sum.
    fn phase_forest(
        &self,
        dims: Dims,
        data: (&Self::Vector, &Self::Vector),
        scratch: &mut [Self::Vector; 2],
        forest: &mut Self::Vector,
    ) -> Result<()>;
    /// `theta = phi + 2 pi (k - c)`, `k` the turns of the forest and `c` one whole number per tree
    /// that brings its mean closest to 0; 0 where `trust` is. The first scratch vector becomes 1
    /// at the root of every tree and 0 elsewhere, the second the number of next neighbours in the
    /// region that `theta` leaves more than half a turn from the voxel.
    fn turn(
        &self,
        dims: Dims,
        data: (&Self::Vector, &Self::Vector, &Self::Vector),
        scratch: &mut [Self::Vector; 3],
        theta: &mut Self::Vector,
    ) -> Result<()>;
}

impl Regions for CpuSpace<'_> {
    fn trust(
        &self,
        dims: Dims,
        rule: Trust,
        (z, phi): (&CpuVector, &mut CpuVector),
        (w, lead): (&CpuWeights, Lead),
        trust: &mut CpuVector,
    ) -> Result<()> {
        let data = (z.get(), phi.get_mut()?);
        cpu_regions::trust(self, dims, rule, data, (w.get(), lead), trust.get_mut()?)
    }

    fn phase_forest(
        &self,
        dims: Dims,
        (trust, phi): (&CpuVector, &CpuVector),
        _: &mut [Self::Vector; 2],
        forest: &mut CpuVector,
    ) -> Result<()> {
        cpu_regions::forest(self, dims, (trust.get(), phi.get()), forest.get_mut()?)
    }

    fn turn(
        &self,
        dims: Dims,
        (trust, phi, forest): (&CpuVector, &CpuVector, &CpuVector),
        [roots, breaks, _]: &mut [Self::Vector; 3],
        theta: &mut CpuVector,
    ) -> Result<()> {
        let data = (trust.get(), phi.get(), forest.get());
        let marks = (roots.get_mut()?, breaks.get_mut()?);
        cpu_regions::turn(self, dims, data, marks, theta.get_mut()?)
    }
}
