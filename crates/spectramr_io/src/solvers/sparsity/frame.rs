//! `R(x) = lam ||K x||_1`, `K` a stack of circular convolutions of every plane: `u_b = F^H m_b F x`
//! and `K^H u = F^H sum_b conj(m_b) F u_b`, exact adjoints for any filters, with `||K||^2` the largest
//! `sum_b |m_b|^2`. The multipliers come from [`super::filters`].

use super::filters::{Bands, shearlets, undecimated};
use crate::core::error::{Error, Result};
use crate::sample::args::Ty;
use crate::solvers::Backend;
use crate::solvers::check::Shape;
use crate::solvers::params::{Default, Must, ParamSpec, Params};
use crate::solvers::reg::{Pair, Split};
use crate::solvers::space::{C32, Coef, Coils, Grid, Lead, Norm, Op, Space, num, per};
use crate::solvers::splitting::terms::Term;

pub const UNDECIMATED: Pair = Pair {
    g: "l1_of_details",
    transform: "undecimated_wavelet",
    exact_prox: false,
    quadratic: false,
};
pub const SHEARLET: Pair = Pair {
    transform: "shearlet",
    ..UNDECIMATED
};

const LEVELS: ParamSpec = ParamSpec {
    name: "levels",
    ty: Ty::Int,
    default: Default::Int(3),
    must: Must::AtLeast(1.0),
    doc: "Scales; 2^levels must not exceed H or W, which it need not divide.",
};
const COARSE: ParamSpec = ParamSpec {
    name: "threshold_approximation",
    ty: Ty::Bool,
    default: Default::Bool(false),
    must: Must::Any,
    doc: "Penalise the coarse band as well.",
};
const FILTER: ParamSpec = ParamSpec {
    name: "wavelet",
    ty: Ty::Text,
    default: Default::Text("db4"),
    must: Must::OneOf(&["haar", "db2", "db4"]),
    doc: "The orthonormal filter the bands are made of.",
};
pub const FRAME: &[ParamSpec] = &[FILTER, LEVELS, COARSE];

/// Refuses more levels than the plane has octaves.
pub fn levels_fit(method: &str, s: &Shape, p: &Params) -> Result<()> {
    let (levels, side) = (p.count("levels")?, s.coils.grid.h.min(s.coils.grid.w));
    if levels > side.max(1).ilog2() as usize {
        return Err(Error::Value(format!(
            "{method}: levels = {levels} needs a plane of at least 2^{levels} along each axis, got \
             {} x {}",
            s.coils.grid.h, s.coils.grid.w
        )));
    }
    Ok(())
}

pub struct Frame<S: Space> {
    lam: S::Scalars,
    /// `R(x) = factor lam ||K x||_1` with `||K|| = 1`.
    factor: f64,
    bands: Coils,
    single: Coils,
    m: S::Vector,
    /// `sum |m|^2` in the DFT's order.
    power: S::Weights,
    image: S::Vector,
    wide: S::Vector,
    tmp: S::Vector,
}

impl<S: Backend> Frame<S> {
    /// On images of `grid`.
    pub fn new(s: &S, lam: S::Scalars, grid: Grid, bands: Bands, coarse: bool) -> Result<Self> {
        let (bands, factor) = bands.weighted(coarse);
        let single = Coils {
            grid,
            sets: 1,
            coils: 1,
            maps: Lead::ONE,
        };
        let c = Coils {
            coils: bands.count(),
            ..single
        };
        let narrow = |z: &crate::kernels::linalg::C64| C32::new(z.re as f32, z.im as f32);
        let m: Vec<C32> = bands.m.iter().map(narrow).collect();
        let power: Vec<f32> = bands.power().iter().map(|v| *v as f32).collect();
        Ok(Frame {
            lam,
            factor,
            m: s.shared(&m)?,
            power: s.dft_order((&s.weights(&power)?, Lead::ONE), bands.plane, false)?,
            image: s.vector(grid.n())?,
            wide: s.vector(c.data())?,
            tmp: s.vector(c.data())?,
            bands: c,
            single,
        })
    }

    fn plane(&self) -> (usize, usize) {
        (self.bands.grid.h, self.bands.grid.w)
    }

    fn radius(&self) -> Coef<'_, S::Scalars> {
        Coef {
            k: self.factor,
            s: Some(&self.lam),
        }
    }
}

/// The term of a call: the shearlet system, or the undecimated wavelet.
pub fn frame<S: Backend>(
    s: &S,
    p: &Params,
    lam: S::Scalars,
    grid: Grid,
    shear: bool,
) -> Result<Frame<S>> {
    let make = if shear { shearlets } else { undecimated };
    let bands = make(p.text("wavelet")?, p.count("levels")?, (grid.h, grid.w))?;
    Frame::new(s, lam, grid, bands, p.flag("threshold_approximation")?)
}

impl<S: Backend> Split<S> for Frame<S> {
    fn dual_len(&self) -> usize {
        self.bands.data()
    }

    fn analyse(&mut self, s: &S, x: &S::Vector, u: &mut S::Vector) -> Result<()> {
        let plane = self.plane();
        s.copy(x, &mut self.image)?;
        s.fft2c(plane, false, &mut self.image, &mut self.tmp)?;
        s.expand(&self.bands, &self.m, &self.image, u)?;
        s.fft2c(plane, true, u, &mut self.tmp)
    }

    fn synthesise(&mut self, s: &S, u: &S::Vector, x: &mut S::Vector) -> Result<()> {
        let plane = self.plane();
        s.copy(u, &mut self.wide)?;
        s.fft2c(plane, false, &mut self.wide, &mut self.tmp)?;
        s.combine(&self.bands, &self.m, &self.wide, x)?;
        s.fft2c(plane, true, x, &mut self.tmp)
    }

    fn dual_prox(&mut self, s: &S, _: &S::Scalars, u: &mut S::Vector) -> Result<()> {
        s.clip(self.radius(), self.plane(), (0, 0), u)
    }

    /// The multipliers are scaled to 1 in float64 and rounded.
    fn norm2(&self) -> f64 {
        1.0 + 1e-6
    }
}

impl<S: Backend> Term<S> for Frame<S> {
    /// `K^H K` is one convolution.
    fn add_normal(
        &mut self,
        s: &S,
        rho: &S::Scalars,
        v: &S::Vector,
        (_, image): (&mut S::Vector, &mut S::Vector),
        out: &mut S::Vector,
    ) -> Result<()> {
        s.copy(v, image)?;
        s.filter(&self.single, (&self.power, Lead::ONE), image)?;
        s.axpby(per(rho), image, num(1.0), out)
    }

    fn value_of(&mut self, s: &S, u: &mut S::Vector, out: &S::Scalars) -> Result<()> {
        s.measure(Norm::One, self.plane(), (0, 0), u, out)?;
        s.map(Op::Mul, per(out), self.radius(), out)
    }
}
