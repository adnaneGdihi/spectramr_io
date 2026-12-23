//! Lane: methods whose prox is the caller's denoiser: plug-and-play (Venkatakrishnan 2013) and
//! regularisation by denoising (Romano 2017).
//!
//! The iteration is a state the caller drives. [`State::start`] leaves the first image to denoise
//! in [`State::point`]; the caller replaces it by the denoiser's output and calls
//! [`State::step`], which ends the iteration and leaves the next one. The state borrows no space,
//! so on CUDA every call brings a new space over the same workspace, and all buffers are taken in
//! `start`. [`State::finish`] reports, and may be called between any two steps.
//!
//! No objective is reported: a denoiser is the prox of a function only if it happens to be one.

use super::check::Shape;
use super::methods::screen::Screen;
use super::methods::{Inputs, Record, Stat, rhs};
use super::ops::{Operator, sense::Sense};
use super::params::Params;
use super::space::{Given, Lead, Norm, Space, num};
use crate::core::error::{Error, Result};

pub mod host;
mod pnp_admm;
mod pnp_fista;
mod red;
mod shifted;

/// What every method of the lane iterates with: `A`, `b = A^H y` and the bound of `||A||^2`.
pub struct Core<S: Space> {
    pub a: Sense<S>,
    pub b: S::Vector,
    pub lip: S::Scalars,
}

macro_rules! denoised {
    ($($module:ident $scheme:ident),* $(,)?) => {
        /// The rows of the methods that ask for a denoiser.
        pub static SOLVERS: &[&super::meta::SolverMeta] = &[$(&$module::META),*];

        $(const _: () = assert!($module::META.composes());)*

        enum Scheme<S: Space> { $($scheme($module::$scheme<S>)),* }

        impl<S: Space> Scheme<S> {
            fn start(
                name: &str,
                s: &S,
                c: &mut Core<S>,
                p: &Params,
                x0: &S::Vector,
                rec: &Record<S>,
            ) -> Result<Self> {
                $(if name == $module::META.name {
                    return $module::$scheme::start(s, c, p, x0, rec).map(Scheme::$scheme);
                })*
                Err(Error::Value(format!("{name:?} is not a method that asks for a denoiser")))
            }

            /// The first half of an iteration: leaves the image to denoise in `v`.
            fn propose(&mut self, s: &S, c: &mut Core<S>) -> Result<()> {
                match self { $(Scheme::$scheme(m) => m.propose(s, c)),* }
            }

            /// The second half, `v` denoised; `false` once the solve has ended.
            fn accept(&mut self, s: &S, c: &mut Core<S>) -> Result<bool> {
                match self { $(Scheme::$scheme(m) => m.accept(s, c)),* }
            }

            fn v(&mut self) -> &mut S::Vector {
                match self { $(Scheme::$scheme(m) => m.v()),* }
            }

            fn x(&self) -> &S::Vector {
                match self { $(Scheme::$scheme(m) => m.x()),* }
            }

            fn gate(&self) -> &super::algo::stop::Gate<S> {
                match self { $(Scheme::$scheme(m) => m.gate()),* }
            }
        }
    };
}
denoised! {pnp_fista PnpFista, pnp_admm PnpAdmm, red Red}

/// The arrays of a call, which the state keeps.
pub struct Owned<S: Space> {
    pub y: Given<S::Vector>,
    pub maps: Option<S::Vector>,
    /// The mask, times the square root of any weights.
    pub mask: (S::Weights, Lead),
    pub x_init: Option<S::Vector>,
}

/// A solve between two calls of the denoiser.
pub struct State<S: Space> {
    core: Core<S>,
    scheme: Scheme<S>,
    y: Given<S::Vector>,
    screen: Screen<S>,
    pub rec: Record<S>,
    running: bool,
}

impl<S: Space> State<S> {
    /// Method `name` on a call `check::hard` has passed, up to its first image to denoise.
    pub fn start(
        s: &S,
        name: &str,
        shape: &Shape,
        p: &Params,
        call: Owned<S>,
        rec: Record<S>,
    ) -> Result<Self> {
        rec.clear(s)?;
        let given = Inputs {
            coils: shape.coils,
            y: borrowed(&call.y),
            maps: call.maps,
            mask: call.mask,
            x_init: call.x_init.as_ref(),
            x_ref: None,
            geometry: &[],
            axes: &shape.axes,
            arrays: vec![],
        };
        let screen = Screen::new(s, name, &given)?;
        let (maps, mask) = (given.maps, given.mask);
        let mut a = Sense::new(s, shape.coils, maps, mask)?;
        let mut b = s.vector(a.image_len())?;
        rhs(s, &mut a, borrowed(&call.y), &mut b)?;
        let plane = (shape.coils.grid.h, shape.coils.grid.w);
        s.measure(Norm::Peak, plane, (0, 0), &b, rec.at(Stat::DataScale))?;
        rec.norm2(s, &mut a, p.maybe("lipschitz")?)?;
        let lip = s.scalars(0.0)?;
        let bound = super::space::per(rec.at(Stat::Lipschitz));
        s.map(super::space::Op::Add, bound, num(0.0), &lip)?;
        let mut core = Core { a, b, lip };
        let mut x0 = s.vector(core.a.image_len())?;
        s.copy(screen.x_init.as_ref().unwrap_or(&core.b), &mut x0)?;
        let mut scheme = Scheme::start(name, s, &mut core, p, &x0, &rec)?;
        scheme.propose(s, &mut core)?;
        Ok(State {
            core,
            scheme,
            y: call.y,
            screen,
            rec,
            running: true,
        })
    }

    /// The image to denoise, `(items, h, w)`: the caller overwrites it with the result.
    pub fn point(&mut self) -> &mut S::Vector {
        self.scheme.v()
    }

    /// Whether another step is due.
    pub fn running(&self) -> bool {
        self.running
    }

    /// Ends the iteration with the denoised [`State::point`] and leaves the next one there; `false`
    /// once the solve has ended.
    pub fn step(&mut self, s: &S) -> Result<bool> {
        if !self.running {
            return Err(Error::Value(
                "the solve has ended: max_iter is reached or every item has stopped".into(),
            ));
        }
        self.running = self.scheme.accept(s, &mut self.core)?;
        if self.running {
            self.scheme.propose(s, &mut self.core)?;
        }
        Ok(self.running)
    }

    /// The iterate into `out`, and the record. It changes nothing a later step reads.
    pub fn finish(&mut self, s: &S, out: &mut S::Vector) -> Result<()> {
        let rec = &self.rec;
        s.copy(self.scheme.x(), out)?;
        rec.gate(s, self.scheme.gate())?;
        if let Given::Kspace(y) = &self.y {
            rec.objective(s, &mut self.core.a, (&*out, y), None)?;
            rec.put(s, Stat::Objective, num(f64::NAN))?;
        }
        self.screen.close(s, std::slice::from_mut(out), rec)
    }
}

fn borrowed<T>(y: &Given<T>) -> Given<&T> {
    match y {
        Given::Kspace(v) => Given::Kspace(v),
        Given::Adjoint(v) => Given::Adjoint(v),
    }
}

#[cfg(test)]
mod tests;
