//! The named methods: each file holds its [`SolverMeta`] row and one generic `run` that builds an
//! operator, a regulariser and an algorithm on the space it is given. The foundation's methods are
//! here; every other lane keeps its own in its own directory, listed by its own `methods!`.

use super::Backend;
use super::meta::SolverMeta;
use super::ops::Operator;
use super::params::Params;
use super::space::{Coils, Given, Lead, Op, Space, num, per};
use crate::core::error::{Error, Result};

/// One lane's list: `SOLVERS` and the `run` that finds a method in it. A row whose algorithm does
/// not take its regularisers, or that states no `needs_phase`, is a compile error.
macro_rules! methods {
    ($($module:ident),* $(,)?) => {
        /// The methods of this list.
        pub static SOLVERS: &[&$crate::solvers::meta::SolverMeta] = &[$(&$module::META),*];

        $(const _: () = assert!(
            $module::META.composes(),
            concat!(stringify!($module), ": its algorithm does not take its regularisers")
        );
        const _: () = assert!(
            $module::META.states_its_phase(),
            concat!(stringify!($module), ": needs_phase is not stated")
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
mod record;
pub(super) mod screen;
pub mod sparse;
mod zero_filled;

pub use record::{Record, STATS, Stat};

lanes! { foundation, kspace, splitting, lowrank, noncart, nonlinear, signal, field, fit, dynamic, priors, qmri, krylov, sparsity, contrast }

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
