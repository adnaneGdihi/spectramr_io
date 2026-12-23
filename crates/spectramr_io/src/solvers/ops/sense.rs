//! Cartesian SENSE, `A = M F S`: coil maps `S`, the centred orthonormal DFT `F` (`fft2c`) and a
//! real weight `M` on k-space: the sampling mask, or its product with the square root of a weight of
//! the squared error. `A^H A = S^H F^H M^2 F S` runs without the centring shifts. Without maps the
//! data has one coil and `S = 1`. The data `y` is as measured, before `M`.

use super::super::space::{Coils, Lead, Op, Space, num, per};
use super::Operator;
use crate::core::error::{Error, Result};

pub struct Sense<S: Space> {
    c: Coils,
    maps: Option<S::Vector>,
    mask: S::Weights,
    lead: Lead,
    /// `M^2` in the DFT's order.
    power: S::Weights,
    y: S::Vector,
    tmp: S::Vector,
    /// The bound of `||A||^2` in place of its own.
    top: Option<S::Scalars>,
}

impl<S: Space> Sense<S> {
    /// `maps` is `(c.maps, sets, C, h, w)`, `mask` `(lead, h, w)`.
    pub fn new(
        s: &S,
        c: Coils,
        maps: Option<S::Vector>,
        (mask, lead): (S::Weights, Lead),
    ) -> Result<Self> {
        if maps.is_none() && (c.coils, c.sets) != (1, 1) {
            return Err(Error::Value(format!(
                "SENSE of {} coils needs coil maps",
                c.coils
            )));
        }
        Ok(Sense {
            power: s.dft_order((&mask, lead), (c.grid.h, c.grid.w), true)?,
            y: s.vector(c.data())?,
            tmp: s.vector(c.data())?,
            top: None,
            c,
            maps,
            mask,
            lead,
        })
    }

    /// The operator with the bound `top` of `||A||^2`.
    pub fn bounded(self, top: S::Scalars) -> Self {
        Sense {
            top: Some(top),
            ..self
        }
    }

    /// The coil maps it was built with.
    pub fn maps(&self) -> Option<&S::Vector> {
        self.maps.as_ref()
    }

    fn plane(&self) -> (usize, usize) {
        (self.c.grid.h, self.c.grid.w)
    }

    /// `||M 1||^2` per item, the data's measured weight, in the operator's own scratch.
    pub fn measured(&mut self, s: &S, out: &S::Scalars) -> Result<()>
    where
        S: crate::solvers::fit::Ops,
    {
        s.fill(1.0, &mut self.y)?;
        s.weigh(&self.c, (&self.mask, self.lead), &mut self.y)?;
        s.dot(&self.y, &self.y, out)
    }

    /// `x = S^H F^H M^power y`.
    fn back(&mut self, s: &S, y: &S::Vector, power: usize, x: &mut S::Vector) -> Result<()> {
        s.copy(y, &mut self.y)?;
        for _ in 0..power {
            s.weigh(&self.c, (&self.mask, self.lead), &mut self.y)?;
        }
        s.fft2c(self.plane(), true, &mut self.y, &mut self.tmp)?;
        match &self.maps {
            Some(m) => s.combine(&self.c, m, &self.y, x),
            None => s.copy(&self.y, x),
        }
    }
}

impl<S: Space> Operator<S> for Sense<S> {
    fn image_len(&self) -> usize {
        self.c.image()
    }

    fn data_len(&self) -> usize {
        self.c.data()
    }

    fn forward(&mut self, s: &S, x: &S::Vector, y: &mut S::Vector) -> Result<()> {
        match &self.maps {
            Some(m) => s.expand(&self.c, m, x, y)?,
            None => s.copy(x, y)?,
        }
        s.fft2c(self.plane(), false, y, &mut self.tmp)?;
        s.weigh(&self.c, (&self.mask, self.lead), y)
    }

    fn adjoint(&mut self, s: &S, y: &S::Vector, x: &mut S::Vector) -> Result<()> {
        self.back(s, y, 1, x)
    }

    fn rhs(&mut self, s: &S, y: &S::Vector, x: &mut S::Vector) -> Result<()> {
        self.back(s, y, 2, x)
    }

    fn normal(&mut self, s: &S, x: &S::Vector, out: &mut S::Vector) -> Result<()> {
        let w = (&self.power, self.lead);
        s.gram(&self.c, self.maps.as_ref(), w, x, (&mut self.y, out))
    }

    fn misfit(
        &mut self,
        s: &S,
        x: Option<&S::Vector>,
        y: &S::Vector,
        out: &S::Scalars,
    ) -> Result<()> {
        match (x, &self.maps) {
            (Some(x), Some(m)) => s.expand(&self.c, m, x, &mut self.y)?,
            (Some(x), None) => s.copy(x, &mut self.y)?,
            (None, _) => s.copy(y, &mut self.y)?,
        }
        if x.is_some() {
            s.fft2c(self.plane(), false, &mut self.y, &mut self.tmp)?;
            s.axpby(num(-1.0), y, num(1.0), &mut self.y)?;
        }
        s.weigh(&self.c, (&self.mask, self.lead), &mut self.y)?;
        s.dot(&self.y, &self.y, out)
    }

    /// `||S||^2 max |M|^2`: `F` is unitary.
    fn bound(&mut self, s: &S, out: &S::Scalars) -> Result<bool> {
        if let Some(top) = &self.top {
            s.map(Op::Add, per(top), num(0.0), out)?;
            return Ok(true);
        }
        let peak = s.scalars(1.0)?;
        s.weight_peak((&self.power, self.lead), self.plane(), &peak)?;
        match &self.maps {
            Some(m) => s.map_power(&self.c, m, out)?,
            None => s.map(Op::Add, num(1.0), num(0.0), out)?,
        }
        s.map(Op::Mul, per(out), per(&peak), out)?;
        Ok(true)
    }
}
