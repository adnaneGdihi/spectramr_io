//! Temporal total variation `lam sum |x_(t+1) - x_t|` of a series of frames.

use crate::core::error::Result;
use crate::solvers::Backend;
use crate::solvers::reg::{Pair, Split};
use crate::solvers::space::{Norm, Op, Space, per};
use crate::solvers::splitting::terms::Term;
use crate::solvers::splitting::{Along, Stencil};

pub const PAIR: Pair = Pair {
    g: "l1",
    transform: "temporal_differences",
    exact_prox: false,
    quadratic: false,
};

pub struct TemporalTv<S: Space> {
    lam: S::Scalars,
    /// `(frames, elements of a frame)`: a series is one plane whose rows are its frames, so the
    /// difference between frames is the one between rows.
    series: (usize, usize),
    /// From the last frame to the first as well.
    periodic: bool,
}

impl<S: Space> TemporalTv<S> {
    pub fn new(lam: S::Scalars, series: (usize, usize), periodic: bool) -> Self {
        TemporalTv {
            lam,
            series,
            periodic,
        }
    }

    fn n(&self) -> usize {
        self.series.0 * self.series.1
    }

    fn difference(&self, adjoint: bool) -> Stencil {
        Stencil {
            along: Along::H,
            adjoint,
            neumann: !self.periodic,
        }
    }
}

impl<S: Backend> Split<S> for TemporalTv<S> {
    fn dual_len(&self) -> usize {
        self.n()
    }

    fn analyse(&mut self, s: &S, x: &S::Vector, u: &mut S::Vector) -> Result<()> {
        let d = self.difference(false);
        s.stencil(self.series, self.n(), d, (1.0, false), (x, 0), (u, 0))
    }

    fn synthesise(&mut self, s: &S, u: &S::Vector, x: &mut S::Vector) -> Result<()> {
        let d = self.difference(true);
        s.stencil(self.series, self.n(), d, (1.0, false), (u, 0), (x, 0))
    }

    fn dual_prox(&mut self, s: &S, _: &S::Scalars, u: &mut S::Vector) -> Result<()> {
        s.clip(per(&self.lam), self.series, (0, 0), u)
    }

    /// `|a - b|^2 <= 2 |a|^2 + 2 |b|^2`, every frame in two differences.
    fn norm2(&self) -> f64 {
        4.0
    }
}

impl<S: Backend> Term<S> for TemporalTv<S> {
    fn value_of(&mut self, s: &S, u: &mut S::Vector, out: &S::Scalars) -> Result<()> {
        s.measure(Norm::One, self.series, (0, 0), u, out)?;
        s.map(Op::Mul, per(out), per(&self.lam), out)
    }
}
