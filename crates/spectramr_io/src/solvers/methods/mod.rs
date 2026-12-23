//! The named methods: each file holds its [`SolverMeta`] row and one generic `run` that builds an
//! operator, a regulariser and an algorithm on the space it is given. The foundation's methods are
//! here; every other lane keeps its own in its own directory, listed by its own `methods!`.

use super::Backend;
use super::algo::power::{Source, norm2};
use super::meta::SolverMeta;
use super::ops::Operator;
use super::params::Params;
use super::reg::Prox;
use super::space::{Coef, Coils, Given, Lead, Op, Space, num, per};
use crate::core::error::{Error, Result};

/// One lane's list: `SOLVERS` and the `run` that finds a method in it. A row whose algorithm does
/// not take its regularisers is a compile error.
macro_rules! methods {
    ($($module:ident),* $(,)?) => {
        /// The methods of this list.
        pub static SOLVERS: &[&$crate::solvers::meta::SolverMeta] = &[$(&$module::META),*];

        $(const _: () = assert!(
            $module::META.composes(),
            concat!(stringify!($module), ": its algorithm does not take its regularisers")
        );)*

        /// Solves with `name` of this list.
        #[allow(unused_variables)]
        pub fn run<S: $crate::solvers::Backend>(
            name: &str,
            s: &S,
            i: $crate::solvers::methods::Inputs<S>,
            p: &$crate::solvers::params::Params,
            out: &mut [S::Vector],
            rec: &$crate::solvers::methods::Record<S>,
        ) -> $crate::core::error::Result<()> {
            $(if name == $module::META.name {
                return $module::run(s, i, p, out, rec);
            })*
            Err($crate::core::error::Error::Value(format!("unknown solver {name:?}")))
        }
    };
}
pub(super) use methods;

/// The lanes' lists, one registry.
macro_rules! lanes {
    ($($lane:path),* $(,)?) => {
        /// Every named method.
        pub fn solvers() -> impl Iterator<Item = &'static SolverMeta> {
            use $crate::solvers::*;
            [$({ use $lane as lane; lane::SOLVERS }),*].into_iter().flatten().copied()
        }

        /// Solves with method `name`, filling its row's `outputs` in `out` and its record
        /// `rec`.
        pub fn run<S: Backend>(
            name: &str,
            s: &S,
            i: Inputs<S>,
            p: &Params,
            out: &mut [S::Vector],
            rec: &Record<S>,
        ) -> Result<()> {
            use $crate::solvers::*;
            rec.clear(s)?;
            let screen = screen::Screen::new(s, name, &i)?;
            let mut i: Inputs<S> = i;
            (i.x_init, i.x_ref) = (screen.x_init.as_ref(), screen.x_ref.as_ref());
            $({
                use $lane as lane;
                if lane::SOLVERS.iter().any(|m| m.name == name) {
                    lane::run(name, s, i, p, out, rec)?;
                    return screen.close(s, out, rec);
                }
            })*
            Err(Error::Value(format!("unknown solver {name:?}")))
        }
    };
}

pub(super) mod cg_sense;
pub mod foundation;
mod l1_image;
pub mod l1_wavelet;
mod muse;
pub(super) mod screen;
pub mod sparse;
mod zero_filled;

lanes! { foundation, kspace, splitting, lowrank, noncart, nonlinear, signal, field, fit, dynamic }

/// The arrays of one call.
pub struct Inputs<'a, S: Space> {
    pub coils: Coils,
    pub y: Given<&'a S::Vector>,
    pub maps: Option<S::Vector>,
    /// The mask, times the square root of any weights.
    pub mask: (S::Weights, Lead),
    pub x_init: Option<&'a S::Vector>,
    pub x_ref: Option<&'a S::Vector>,
    /// The host's copy of the mask, `(lead, h, w)`: a method that shapes its work by the sampling
    /// pattern reads it in setup.
    pub geometry: &'a [f32],
    /// The extents of the coupled axes.
    pub axes: &'a [usize],
    pub arrays: Vec<Named<S>>,
}

/// One of the method's own arrays.
pub struct Named<S: Space> {
    pub name: &'static str,
    /// The items it was given for: 1, or all of a per-item one.
    pub items: usize,
    /// Of one item.
    pub dims: Vec<usize>,
    pub data: Array<S>,
}

pub enum Array<S: Space> {
    Complex(S::Vector),
    Real(S::Weights),
}

/// `b = A^H y`, as given or applied.
pub fn rhs<S: Space>(
    s: &S,
    a: &mut impl Operator<S>,
    y: Given<&S::Vector>,
    b: &mut S::Vector,
) -> Result<()> {
    match y {
        Given::Kspace(y) => a.rhs(s, y, b),
        Given::Adjoint(v) => s.copy(v, b),
    }
}

impl<S: Space> Inputs<'_, S> {
    /// The complex array `name` and its dims, when it was given.
    pub fn complex(&self, name: &str) -> Option<(&S::Vector, &[usize])> {
        self.arrays.iter().find_map(|a| match &a.data {
            Array::Complex(v) if a.name == name => Some((v, &a.dims[..])),
            _ => None,
        })
    }

    /// [`Inputs::complex`] with the array's leading items, 1 when every item shares it.
    pub fn complex_lead(&self, name: &str) -> Option<(&S::Vector, &[usize], usize)> {
        self.arrays.iter().find_map(|a| match &a.data {
            Array::Complex(v) if a.name == name => Some((v, &a.dims[..], a.items)),
            _ => None,
        })
    }

    /// The float32 array `name` and its dims, when it was given.
    pub fn real(&self, name: &str) -> Option<(&S::Weights, &[usize])> {
        self.arrays.iter().find_map(|a| match &a.data {
            Array::Real(v) if a.name == name => Some((v, &a.dims[..])),
            _ => None,
        })
    }
}

macro_rules! stats {
    ($($(#[$doc:meta])* $v:ident = $s:literal),* $(,)?) => {
        /// One float64 per item that a solve reports; NaN where a method has none.
        #[derive(Clone, Copy, Debug, PartialEq, Eq)]
        pub enum Stat { $($(#[$doc])* $v),* }

        /// The names of [`Stat`], in order.
        pub const STATS: &[&str] = &[$($s),*];
    };
}

stats! {
    /// `super::space::status`.
    Status = "status",
    Iterations = "iterations",
    /// The method's own test quantity at its last iteration.
    Residual = "residual",
    /// `||A x - y|| / ||y||` over the measured samples; NaN when only `A^H y` was given.
    DataResidual = "data_residual",
    Objective = "objective",
    /// `max |A^H y|`, what a relative weight of a 1-homogeneous penalty multiplies.
    DataScale = "data_scale",
    /// The penalty weight in the objective's own units.
    Lam = "lambda_absolute",
    /// The bound of `||A||^2`.
    Lipschitz = "lipschitz",
    /// How: 0 the closed bound, 1 from a power iteration, 2 given.
    From = "lipschitz_source",
    Step = "step",
    /// ADMM's penalty.
    Rho = "rho",
    /// The absolute weight of a second, sparse penalty; NaN where a method has one penalty.
    LamSparse = "lambda_sparse",
    /// The 95th percentile of the g-factor of fitted interpolation weights.
    GFactorP95 = "g_factor_p95",
    /// The share of a lifted matrix's energy beyond the kept singular values.
    TailEnergy = "tail_energy",
    /// Iterations in which the item took a full eigendecomposition.
    FullSteps = "full_eigh_steps",
    /// Iterations that tried the subspace of the previous one.
    SubspaceSteps = "subspace_steps",
    /// The absolute weight along the motion states; NaN where a method has none.
    LamMotion = "lambda_motion",
}

/// A solve's [`STATS`], one set of scalars each.
pub struct Record<S: Space>(pub Vec<S::Scalars>);

impl<S: Space> Record<S> {
    pub(in crate::solvers) fn clear(&self, s: &S) -> Result<()> {
        (self.0.iter()).try_for_each(|v| s.map(Op::Add, num(f64::NAN), num(0.0), v))
    }

    pub fn at(&self, k: Stat) -> &S::Scalars {
        &self.0[k as usize]
    }

    pub fn put(&self, s: &S, k: Stat, v: Coef<S::Scalars>) -> Result<()> {
        s.map(Op::Add, v, num(0.0), self.at(k))
    }

    /// The bound of `||A||^2`, `given` or found, and how it was obtained. A `given` one below the
    /// operator's own is refused, which on CUDA waits for the device once, in setup; an item whose
    /// operator is 0 keeps the bound 0.
    pub fn norm2(&self, s: &S, a: &mut impl Operator<S>, given: Option<f64>) -> Result<Source> {
        let out = self.at(Stat::Lipschitz);
        let from = match given {
            Some(v) => {
                if a.bound(s, out)? {
                    let low = |b: &&f64| v < **b * (1.0 - 1e-6);
                    if let Some(b) = s.read(out)?.iter().flatten().find(low) {
                        return Err(Error::Value(format!(
                            "lipschitz = {v} is below the bound {b} of ||A||^2: the iteration \
                             would diverge"
                        )));
                    }
                    s.map(Op::Gate, num(v), per(out), out)?;
                } else {
                    s.map(Op::Add, num(v), num(0.0), out)?;
                }
                Source::Given
            }
            None => norm2(s, a, 0, out)?,
        };
        self.put(s, Stat::From, num(f64::from(from as u8)))?;
        Ok(from)
    }

    /// A direct method's record: converged, no iteration. The shared screen marks `no_signal`.
    pub fn done(&self, s: &S) -> Result<()> {
        let converged = super::space::status::CONVERGED;
        self.put(s, Stat::Status, num(converged))?;
        self.put(s, Stat::Iterations, num(0.0))
    }

    /// NaN for `stats` of every item whose status is non-finite: it has nothing to report.
    pub fn unreported_where_nonfinite(&self, s: &S, stats: &[Stat]) -> Result<()> {
        let (nan, state) = (s.scalars(0.0)?, self.at(Stat::Status));
        s.map(
            Op::Sub,
            per(state),
            num(super::space::status::NONFINITE),
            &nan,
        )?;
        s.map(Op::IsZero, per(&nan), num(0.0), &nan)?;
        s.map(Op::Gate, num(f64::NAN), per(&nan), &nan)?;
        stats
            .iter()
            .try_for_each(|&stat| s.map(Op::First, per(&nan), per(self.at(stat)), self.at(stat)))
    }

    /// How a gate ended: status, iterations and its relative test quantity.
    pub fn gate(&self, s: &S, g: &super::algo::stop::Gate<S>) -> Result<()> {
        self.put(s, Stat::Status, per(&g.status))?;
        self.put(s, Stat::Iterations, per(&g.count))?;
        let r = self.at(Stat::Residual);
        s.map(Op::Div, per(&g.size2), per(&g.reference2), r)?;
        s.map(Op::Sqrt, per(r), num(0.0), r)
    }

    /// Adds `k lam Re <u, v>` to the objective.
    pub fn quadratic(
        &self,
        s: &S,
        (k, lam): (f64, &S::Scalars),
        (u, v): (&S::Vector, &S::Vector),
    ) -> Result<()> {
        let (j, extra) = (self.at(Stat::Objective), s.scalars(0.0)?);
        s.dot(u, v, &extra)?;
        s.map(Op::Mul, per(&extra), Coef { k, s: Some(lam) }, &extra)?;
        s.map(Op::Add, per(j), per(&extra), j)
    }

    /// The data residual and the objective at `x`: one application of `A`. From `b = A^H y`
    /// there is no residual, and the objective is `1/2 ||A x||^2 - Re <x, b> + R(x)`, short of the
    /// constant `1/2 ||y||^2`.
    pub fn objective<'a>(
        &self,
        s: &S,
        a: &mut impl Operator<S>,
        (x, y): (&S::Vector, impl Into<Given<&'a S::Vector>>),
        penalty: Option<&mut dyn Prox<S>>,
    ) -> Result<()>
    where
        S::Vector: 'a,
    {
        let (r, j) = (self.at(Stat::DataResidual), self.at(Stat::Objective));
        let fit = s.scalars(0.0)?;
        match y.into() {
            Given::Kspace(y) => {
                // The right-hand side's own size, held in `j` for a moment.
                a.misfit(s, None, y, j)?;
                a.misfit(s, Some(x), y, r)?;
                s.map(Op::Mul, per(r), num(0.5), &fit)?;
                s.map(Op::Div, per(r), per(j), r)?;
                s.map(Op::Sqrt, per(r), num(0.0), r)?;
            }
            Given::Adjoint(b) => {
                let mut ax = s.vector(a.image_len())?;
                a.normal(s, x, &mut ax)?;
                s.dot(x, &ax, &fit)?;
                s.dot(x, b, j)?;
                s.map(Op::Mul, per(&fit), num(0.5), &fit)?;
                s.map(Op::Sub, per(&fit), per(j), &fit)?;
            }
        }
        s.map(Op::Add, num(0.0), num(0.0), j)?;
        if let Some(p) = penalty {
            p.value(s, x, j)?;
        }
        s.map(Op::Add, per(j), per(&fit), j)
    }
}

/// The weight `lam` in the objective's units, `scale` what a relative one multiplies.
pub(in crate::solvers) fn absolute<S: Space>(
    s: &S,
    lam: f64,
    p: &Params,
    scale: &S::Scalars,
    out: &S::Scalars,
) -> Result<()> {
    match p.text("lambda_scale")? {
        "relative" => s.map(Op::Mul, num(lam), per(scale), out),
        "absolute" => s.map(Op::Add, num(lam), num(0.0), out),
        other => Err(Error::Value(format!("unknown lambda_scale {other:?}"))),
    }
}
