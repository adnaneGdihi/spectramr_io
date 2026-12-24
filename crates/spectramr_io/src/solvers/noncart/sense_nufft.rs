//! SENSE over the non-uniform FFT, `A x = W^(1/2) N (S x)`, unnormalised like `kernels::nufft`.
//! `A^H A = S^H (N^H W N) S` runs through the Toeplitz kernel. The data `y` is as measured, before
//! the weights.

use super::super::ops::Operator;
use super::super::space::{Coils, Grid, Lead, Space, num};
use super::transform::{Ops, Spec};
use crate::core::error::{Error, Result};
use crate::kernels::nufft::Geometry;

pub struct SenseNufft<S: Ops> {
    c: Coils,
    /// The coil data of the samples: planes of `(1, M)`, for the weights.
    samples: Coils,
    maps: Option<S::Vector>,
    root: S::Weights,
    lead: Lead,
    t: S::Transform,
    /// Coil images in and out of the transform.
    coil: S::Vector,
    out: S::Vector,
    data: S::Vector,
}

/// What a non-Cartesian call gives beyond the coil data.
pub struct Off<'a, S: Space> {
    pub traj: &'a S::Weights,
    /// The items `(2, M)` trajectories are given for: 1, or the data's.
    pub items: usize,
    /// The frames they are given for: 1, or the data's.
    pub frames: usize,
    pub m: usize,
}

impl<'a, S: Ops> Off<'a, S> {
    pub fn lead(&self) -> Lead {
        Lead {
            items: self.items,
            frames: self.frames,
        }
    }

    pub fn m(&self) -> usize {
        self.m
    }

    /// The description of the transform of this trajectory for the coils `c`.
    pub fn spec<'b>(
        &'b self,
        c: &Coils,
        root: (&'b S::Weights, Lead),
        kernels: bool,
    ) -> Result<Spec<'b, S>> {
        Ok(Spec {
            geo: Geometry::owner_default(c.grid.h, c.grid.w)?,
            traj: self.traj,
            traj_lead: self.lead(),
            root,
            items: c.grid.items,
            frames: c.grid.frames,
            coils: c.coils,
            m: self.m(),
            kernels,
        })
    }
}

/// The planes `(1, M)` of the samples of `c`.
pub fn sample_coils(c: &Coils, m: usize) -> Coils {
    Coils {
        grid: Grid {
            h: 1,
            w: m,
            ..c.grid
        },
        sets: 1,
        ..*c
    }
}

impl<S: Ops> SenseNufft<S> {
    /// `root` is `(lead, M)`; without maps the data has one coil. `normal` builds the Toeplitz
    /// kernels [`Operator::normal`] needs.
    pub fn new(
        s: &S,
        c: Coils,
        maps: Option<S::Vector>,
        off: &Off<S>,
        (root, lead): (S::Weights, Lead),
        normal: bool,
    ) -> Result<Self> {
        if maps.is_none() && (c.coils, c.sets) != (1, 1) {
            return Err(Error::Value(format!(
                "SENSE of {} coils needs coil maps",
                c.coils
            )));
        }
        let t = s.transform(&off.spec(&c, (&root, lead), normal)?)?;
        let samples = sample_coils(&c, off.m());
        Ok(SenseNufft {
            coil: s.vector(c.data())?,
            out: s.vector(c.data())?,
            data: s.vector(samples.data())?,
            c,
            samples,
            maps,
            root,
            lead,
            t,
        })
    }

    fn weigh(&mut self, s: &S, times: usize) -> Result<()> {
        for _ in 0..times {
            s.weigh(&self.samples, (&self.root, self.lead), &mut self.data)?;
        }
        Ok(())
    }

    /// `A x` without the weights into `self.data`.
    fn samples_of(&mut self, s: &S, x: &S::Vector) -> Result<()> {
        match &self.maps {
            Some(m) => s.expand(&self.c, m, x, &mut self.coil)?,
            None => s.copy(x, &mut self.coil)?,
        }
        s.nufft(&mut self.t, false, &self.coil, &mut self.data)
    }

    /// `x = S^H N^H W^(power / 2) y`.
    fn back(&mut self, s: &S, y: &S::Vector, power: usize, x: &mut S::Vector) -> Result<()> {
        s.copy(y, &mut self.data)?;
        self.weigh(s, power)?;
        s.nufft(&mut self.t, true, &self.data, &mut self.coil)?;
        match &self.maps {
            Some(m) => s.combine(&self.c, m, &self.coil, x),
            None => s.copy(&self.coil, x),
        }
    }
}

impl<S: Ops> Operator<S> for SenseNufft<S> {
    fn image_len(&self) -> usize {
        self.c.image()
    }

    fn data_len(&self) -> usize {
        self.samples.data()
    }

    fn forward(&mut self, s: &S, x: &S::Vector, y: &mut S::Vector) -> Result<()> {
        self.samples_of(s, x)?;
        self.weigh(s, 1)?;
        s.copy(&self.data, y)
    }

    fn adjoint(&mut self, s: &S, y: &S::Vector, x: &mut S::Vector) -> Result<()> {
        self.back(s, y, 1, x)
    }

    fn rhs(&mut self, s: &S, y: &S::Vector, x: &mut S::Vector) -> Result<()> {
        self.back(s, y, 2, x)
    }

    fn normal(&mut self, s: &S, x: &S::Vector, out: &mut S::Vector) -> Result<()> {
        match &self.maps {
            Some(m) => {
                s.expand(&self.c, m, x, &mut self.coil)?;
                s.toeplitz(&mut self.t, &self.coil, &mut self.out)?;
                s.combine(&self.c, m, &self.out, out)
            }
            None => s.toeplitz(&mut self.t, x, out),
        }
    }

    fn misfit(
        &mut self,
        s: &S,
        x: Option<&S::Vector>,
        y: &S::Vector,
        out: &S::Scalars,
    ) -> Result<()> {
        match x {
            Some(x) => {
                self.samples_of(s, x)?;
                s.axpby(num(-1.0), y, num(1.0), &mut self.data)?;
            }
            None => s.copy(y, &mut self.data)?,
        }
        self.weigh(s, 1)?;
        s.dot(&self.data, &self.data, out)
    }

    fn bound(&mut self, _: &S, _: &S::Scalars) -> Result<bool> {
        Ok(false)
    }
}
