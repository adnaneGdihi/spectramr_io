//! `lam sum |D x|` with `D` the differences along chosen axes of a series: along its frames, along
//! one of two axes of frames, or along the frames and the two sides of the image together.

use crate::core::error::{Error, Result};
use crate::sample::args::Ty;
use crate::solvers::Backend;
use crate::solvers::params::{Default, Must, ParamSpec, Params};
use crate::solvers::reg::{Pair, Split};
use crate::solvers::space::{Norm, Op, Space, num, per};
use crate::solvers::splitting::terms::Term;
use crate::solvers::splitting::{Along, Group, Stencil};

pub const TEMPORAL: Pair = Pair {
    g: "l1",
    transform: "temporal_differences",
    exact_prox: false,
    quadratic: false,
};
pub const SPATIOTEMPORAL: Pair = Pair {
    g: "l21",
    transform: "spatiotemporal_differences",
    ..TEMPORAL
};

/// The difference `weight (x_(i+1) - x_i)` along one axis of a vector.
#[derive(Clone, Copy, Debug)]
pub struct Axis {
    /// The vector is planes `(rows, columns)`, the difference `along` one of the two. An axis of
    /// `n` frames of `m` elements is the rows of planes `(n, m)`.
    plane: (usize, usize),
    along: Along,
    weight: f64,
    /// From the last to the first as well.
    periodic: bool,
}

impl Axis {
    /// Between `n` consecutive blocks of `m` elements.
    pub fn blocks(n: usize, m: usize, periodic: bool) -> Self {
        Axis {
            plane: (n, m),
            along: Along::H,
            weight: 1.0,
            periodic,
        }
    }

    /// Along the rows or the columns of every image.
    pub fn side(plane: (usize, usize), along: Along, periodic: bool) -> Self {
        Axis {
            plane,
            along,
            weight: 1.0,
            periodic,
        }
    }

    pub fn weighted(self, weight: f64) -> Self {
        Axis { weight, ..self }
    }
}

/// With several axes the penalty is on the length of the vector of an element's differences.
pub struct Differences<S: Space> {
    lam: S::Scalars,
    axes: Vec<Axis>,
    n: usize,
}

impl<S: Space> Differences<S> {
    /// On vectors of `n` elements, each axis' planes a whole number of times in it.
    pub fn new(lam: S::Scalars, axes: Vec<Axis>, n: usize) -> Result<Self> {
        let fits = |a: &Axis| n.is_multiple_of((a.plane.0 * a.plane.1).max(1));
        if axes.is_empty() || !axes.iter().all(fits) {
            return Err(Error::Value(format!(
                "differences along {axes:?} of {n} elements"
            )));
        }
        Ok(Differences { lam, axes, n })
    }

    /// Where the norms look at `x` as planes: all of it counts, so any plane serves.
    fn plane(&self) -> (usize, usize) {
        self.axes[0].plane
    }

    fn stencil(a: &Axis, adjoint: bool) -> Stencil {
        Stencil {
            along: a.along,
            adjoint,
            neumann: !a.periodic,
        }
    }
}

impl<S: Backend> Split<S> for Differences<S> {
    fn dual_len(&self) -> usize {
        self.axes.len() * self.n
    }

    fn analyse(&mut self, s: &S, x: &S::Vector, u: &mut S::Vector) -> Result<()> {
        for (c, a) in self.axes.iter().enumerate() {
            let d = Self::stencil(a, false);
            s.stencil(a.plane, self.n, d, (a.weight, false), (x, 0), (u, c))?;
        }
        Ok(())
    }

    fn synthesise(&mut self, s: &S, u: &S::Vector, x: &mut S::Vector) -> Result<()> {
        for (c, a) in self.axes.iter().enumerate() {
            let d = Self::stencil(a, true);
            s.stencil(a.plane, self.n, d, (a.weight, c > 0), (u, c), (x, 0))?;
        }
        Ok(())
    }

    fn dual_prox(&mut self, s: &S, _: &S::Scalars, u: &mut S::Vector) -> Result<()> {
        let (r, comps) = (per(&self.lam), self.axes.len());
        match comps {
            1 => s.clip(r, self.plane(), (0, 0), u),
            _ => s.group(r, comps, Group::Clip, self.plane(), (0, 0), u),
        }
    }

    /// `|a - b|^2 <= 2 |a|^2 + 2 |b|^2`, every element in two differences of each axis.
    fn norm2(&self) -> f64 {
        self.axes.iter().map(|a| 4.0 * a.weight * a.weight).sum()
    }
}

impl<S: Backend> Term<S> for Differences<S> {
    fn value_of(&mut self, s: &S, u: &mut S::Vector, out: &S::Scalars) -> Result<()> {
        let comps = self.axes.len();
        if comps > 1 {
            s.group(num(0.0), comps, Group::Norm, self.plane(), (0, 0), u)?;
        }
        s.measure(Norm::One, self.plane(), (0, 0), u, out)?;
        s.map(Op::Mul, per(out), per(&self.lam), out)
    }
}

/// The parameter that says where the differences of an axis end.
pub const fn boundary(name: &'static str, default: &'static str) -> ParamSpec {
    ParamSpec {
        name,
        ty: Ty::Text,
        default: Default::Text(default),
        must: Must::OneOf(&["neumann", "periodic"]),
        doc: "neumann: the differences end at the last frame; periodic: it is followed by the \
              first, for a cycle such as binned heart phases.",
    }
}

pub fn periodic(p: &Params, name: &str) -> Result<bool> {
    match p.text(name)? {
        "neumann" => Ok(false),
        "periodic" => Ok(true),
        other => Err(Error::Value(format!("unknown {name} {other:?}"))),
    }
}
