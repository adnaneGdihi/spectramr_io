//! `A x = M D (1 - M_o) x`: the field, inside the region `M`, of the susceptibility `x`. `D` is the
//! dipole convolution, periodic on the volume, self-adjoint with `||D|| <= 2/3`; `M_o` keeps `x`
//! outside a region (the sources of a background field) and is off for a plain dipole operator.

use super::{Dims, Ops, Pixel, channel, voxels};
use crate::core::error::{Error, Result};
use crate::solvers::ops::Operator;
use crate::solvers::space::{Grid, Lead, Op, num, per};

pub struct Dipole<'a, S: Ops> {
    grid: Grid,
    /// `D` and `D^2` in the DFT's order.
    kernel: S::Weights,
    /// The region's weights, and whether `x` lives outside it.
    mask: (&'a S::Weights, Lead),
    outside: bool,
    tmp: Option<S::Vector>,
    fit: Option<S::Vector>,
    other: S::Vector,
}

impl<'a, S: Ops> Dipole<'a, S> {
    #[cfg(test)]
    pub fn new(
        s: &S,
        grid: Grid,
        kernel: &[f64],
        mask: (&'a S::Weights, Lead),
        outside: bool,
    ) -> Result<Self> {
        let kernel: Vec<f32> = kernel.iter().map(|&v| v as f32).collect();
        Self::with(s, grid, s.weights(&kernel)?, mask, outside)
    }

    /// The operator with `D` already the backend's weights.
    pub fn with(
        s: &S,
        grid: Grid,
        kernel: S::Weights,
        mask: (&'a S::Weights, Lead),
        outside: bool,
    ) -> Result<Self> {
        let n = voxels(super::dims(grid));
        Ok(Dipole {
            grid,
            kernel,
            mask,
            outside,
            tmp: Some(s.vector(n)?),
            fit: Some(s.vector(n)?),
            other: s.vector(n)?,
        })
    }

    fn dims(&self) -> Dims {
        super::dims(self.grid)
    }

    fn weigh(&self, s: &S, x: &mut S::Vector) -> Result<()> {
        s.weigh(&channel(self.grid), self.mask, x)
    }

    /// `y = D (1 - M_o) x`, everywhere.
    pub fn field_of(&self, s: &S, x: &S::Vector, y: &mut S::Vector) -> Result<()> {
        self.restrict(s, x, y)?;
        s.vfilter(self.dims(), &self.kernel, y)
    }

    /// `out = (1 - M_o) x`.
    fn restrict(&self, s: &S, x: &S::Vector, out: &mut S::Vector) -> Result<()> {
        let plane = self.grid.plane();
        match self.outside {
            true => s.pixel(Pixel::Outside(self.mask.0, self.mask.1, plane), x, out),
            false => s.copy(x, out),
        }
    }
}

fn scratch() -> Error {
    Error::Runtime("the dipole operator's scratch is in use".into())
}

impl<S: Ops> Operator<S> for Dipole<'_, S> {
    fn image_len(&self) -> usize {
        voxels(self.dims())
    }

    fn data_len(&self) -> usize {
        voxels(self.dims())
    }

    fn forward(&mut self, s: &S, x: &S::Vector, y: &mut S::Vector) -> Result<()> {
        self.field_of(s, x, y)?;
        self.weigh(s, y)
    }

    fn adjoint(&mut self, s: &S, y: &S::Vector, x: &mut S::Vector) -> Result<()> {
        s.copy(y, &mut self.other)?;
        s.weigh(&channel(self.grid), self.mask, &mut self.other)?;
        s.vfilter(self.dims(), &self.kernel, &mut self.other)?;
        self.restrict(s, &self.other, x)
    }

    fn normal(&mut self, s: &S, x: &S::Vector, out: &mut S::Vector) -> Result<()> {
        let mut y = self.tmp.take().ok_or_else(scratch)?;
        self.forward(s, x, &mut y)?;
        self.adjoint(s, &y, out)?;
        self.tmp = Some(y);
        Ok(())
    }

    fn misfit(
        &mut self,
        s: &S,
        x: Option<&S::Vector>,
        y: &S::Vector,
        out: &S::Scalars,
    ) -> Result<()> {
        let mut r = self.tmp.take().ok_or_else(scratch)?;
        s.copy(y, &mut r)?;
        self.weigh(s, &mut r)?;
        if let Some(x) = x {
            let mut ax = self.fit.take().ok_or_else(scratch)?;
            self.forward(s, x, &mut ax)?;
            s.axpby(num(1.0), &ax, num(-1.0), &mut r)?;
            self.fit = Some(ax);
        }
        s.dot(&r, &r, out)?;
        self.tmp = Some(r);
        Ok(())
    }

    /// `(2/3)^2 max |M|^2`.
    fn bound(&mut self, s: &S, out: &S::Scalars) -> Result<bool> {
        let plane = (self.grid.h, self.grid.w);
        s.weight_peak(self.mask, plane, out)?;
        s.map(Op::Mul, per(out), per(out), out)?;
        s.map(Op::Mul, num(4.0 / 9.0), per(out), out)?;
        Ok(true)
    }
}
