//! Off-resonance SENSE with an adjoint that ignores the field: `(A_0^H W A + mu) x = A_0^H W y`,
//! `A` the time-segmented operator of `cg_sense_b0` and `A_0` the same without its field. Two
//! different operators make `A_0^H W A` non-Hermitian, so CG does not apply. An application takes
//! `L + 1` NUFFTs where `A^H W A` takes `2 L`.
//!
//! Where the samples are exactly `A x` it has the solution of `cg_sense_b0`; noisy samples give
//! another one, since `A_0` weighs them otherwise. With the field 0 the two are one system.

use super::{bicgstab, gmres};
use crate::core::error::Result;
use crate::solvers::Backend;
use crate::solvers::algo::power::Source;
use crate::solvers::algo::stop::Gate;
use crate::solvers::meta::*;
use crate::solvers::methods::cg_sense::{Apply, Start, WEIGHT, normal_on};
use crate::solvers::methods::{Inputs, Record, Stat};
use crate::solvers::noncart::cg_sense_b0::{FIELD, SEGMENTS, TIMES, field_of, refuse_field};
use crate::solvers::noncart::sense_b0::SenseB0;
use crate::solvers::noncart::{self, NUFFT, TRAJECTORY, off_grid, refuse_trajectory};
use crate::solvers::ops::Operator;
use crate::solvers::params::{ParamSpec, Params, stop};
use crate::solvers::reg::l2;
use crate::solvers::space::{Op, Space, num, per};

/// What the two rows share.
const ROW: SolverMeta = SolverMeta {
    family: Family::LinearLs,
    operator: "sense_nufft_b0",
    regularisers: &[l2::PAIR],
    tier: 3,
    workflows: &[
        Workflow::Functional,
        Workflow::Structural,
        Workflow::Dynamic,
    ],
    accel_limit: "none hard; the field may turn the phase by less than about half a cycle over \
                  the readout, or the system is far from definite",
    map_sets: Axis::Independent,
    optional: &[Input::Weights, Input::ReferenceImage, Input::InitialImage],
    arrays: &[TRAJECTORY, FIELD, TIMES],
    linear: false,
    convergence: Convergence::LinearSystem,
    ..NUFFT
};

/// `A` whose `rhs` and `normal` use the adjoint without the field. `top` is the bound of the
/// matched `||A||^2`, which `mu` is relative to, as in `cg_sense_b0`.
struct Unmatched<S: noncart::Ops> {
    a: SenseB0<S>,
    top: S::Scalars,
}

impl<S: noncart::Ops> Operator<S> for Unmatched<S> {
    fn image_len(&self) -> usize {
        Operator::<S>::image_len(&self.a)
    }

    fn data_len(&self) -> usize {
        Operator::<S>::data_len(&self.a)
    }

    fn forward(&mut self, s: &S, x: &S::Vector, y: &mut S::Vector) -> Result<()> {
        self.a.forward(s, x, y)
    }

    fn adjoint(&mut self, s: &S, y: &S::Vector, x: &mut S::Vector) -> Result<()> {
        self.a.adjoint(s, y, x)
    }

    fn rhs(&mut self, s: &S, y: &S::Vector, x: &mut S::Vector) -> Result<()> {
        self.a.fieldless(s, y, x)
    }

    fn normal(&mut self, s: &S, x: &S::Vector, out: &mut S::Vector) -> Result<()> {
        self.a.fieldless_normal(s, x, out)
    }

    fn misfit(
        &mut self,
        s: &S,
        x: Option<&S::Vector>,
        y: &S::Vector,
        out: &S::Scalars,
    ) -> Result<()> {
        self.a.misfit(s, x, y, out)
    }

    fn bound(&mut self, s: &S, out: &S::Scalars) -> Result<bool> {
        s.map(Op::Add, per(&self.top), num(0.0), out)?;
        Ok(true)
    }
}

/// A solve of `N x = b` from `x`.
type Solve<S> = fn(
    &S,
    &Params,
    &mut Apply<S>,
    &<S as Space>::Vector,
    Start<<S as Space>::Vector>,
) -> Result<Gate<S>>;

fn run_with<S: Backend>(
    name: &str,
    s: &S,
    i: Inputs<S>,
    p: &Params,
    x: &mut S::Vector,
    rec: &Record<S>,
    solve: Solve<S>,
) -> Result<()> {
    let off = off_grid(name, &i.arrays)?;
    let field = field_of(name, &i.arrays, p)?;
    let mut a = SenseB0::new(s, i.coils, i.maps, &off, &field, i.mask, true)?;
    let top = s.scalars(0.0)?;
    rec.norm2(s, &mut a, None)?;
    s.map(Op::Add, per(rec.at(Stat::Lipschitz)), num(0.0), &top)?;
    let mut a = Unmatched { a, top };
    let data = (i.y, i.x_init, i.x_ref);
    normal_on(s, &mut a, data, p, x, rec, |s, n, b, at| {
        solve(s, p, n, b, at)
    })?;
    rec.put(s, Stat::From, num(f64::from(Source::PowerIteration as u8)))
}

/// `gmres_sense_b0`.
pub mod gmres_sense_b0 {
    use super::*;

    const STOP: &[ParamSpec] = &{
        let mut p = stop(10, 1e-5, 1e-6);
        p[2].default = crate::solvers::params::Default::Int(1);
        p
    };

    pub static META: SolverMeta = SolverMeta {
        name: "gmres_sense_b0",
        doc: "Off-resonance-corrected SENSE from the forward model with the field and an adjoint \
              without it, by restarted GMRES. For noisy data cg_sense_b0 is the better estimate; \
              this one shows what the cheaper adjoint costs.",
        citation: "Saad and Schultz, SIAM J Sci Stat Comput 7:856 (1986); Sutton, Noll and \
                   Fessler, IEEE Trans Med Imaging 22:178 (2003)",
        algorithm: gmres::GMRES,
        params: &[SEGMENTS, WEIGHT, gmres::RESTART, STOP],
        refuse: |s, _| {
            refuse_trajectory("gmres_sense_b0", s)?;
            refuse_field(&META, s)
        },
        ..ROW
    };

    pub fn run<S: Backend>(
        s: &S,
        i: Inputs<S>,
        p: &Params,
        out: &mut [S::Vector],
        rec: &Record<S>,
    ) -> Result<()> {
        run_with(META.name, s, i, p, &mut out[0], rec, |s, p, n, b, at| {
            gmres::solve(s, p.count("restart")?, n, b, at)
        })
    }
}

/// `bicgstab_sense_b0`.
pub mod bicgstab_sense_b0 {
    use super::*;

    const STOP: &[ParamSpec] = &stop(100, 1e-5, 1e-6);

    pub static META: SolverMeta = SolverMeta {
        name: "bicgstab_sense_b0",
        doc: "gmres_sense_b0's system by BiCGSTAB: two applications an iteration and a fixed \
              number of vectors, but its residual rises and falls.",
        citation: "van der Vorst, SIAM J Sci Stat Comput 13:631 (1992); Sutton, Noll and Fessler, \
                   IEEE Trans Med Imaging 22:178 (2003)",
        algorithm: bicgstab::BICGSTAB,
        params: &[SEGMENTS, WEIGHT, STOP],
        refuse: |s, _| {
            refuse_trajectory("bicgstab_sense_b0", s)?;
            refuse_field(&META, s)
        },
        ..ROW
    };

    pub fn run<S: Backend>(
        s: &S,
        i: Inputs<S>,
        p: &Params,
        out: &mut [S::Vector],
        rec: &Record<S>,
    ) -> Result<()> {
        run_with(META.name, s, i, p, &mut out[0], rec, |s, _, n, b, at| {
            bicgstab::solve(s, n, b, at)
        })
    }
}
