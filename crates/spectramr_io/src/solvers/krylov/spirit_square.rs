//! SPIRiT's self-consistency as a square system: the unsampled values `u` for which the kernels
//! predict exactly `u` from the samples `d` and `u` itself, `P (I - G) P u = P G d`, `P` the
//! unsampled points. `I - G` is not Hermitian. `spirit` solves the least squares problem
//! `||(G - I) x||` over all points instead; the fixed point of `spirit_pocs` is this system's
//! solution.

use super::{bicgstab, gmres};
use crate::core::error::Result;
use crate::solvers::Backend;
use crate::solvers::algo::stop::Gate;
use crate::solvers::check::Shape;
use crate::solvers::kspace::KSPACE;
use crate::solvers::kspace::spirit::refuse_kernel;
use crate::solvers::kspace::spirit_op::Spirit;
use crate::solvers::kspace::spirit_pocs::{KERNEL, QUALITY, fitted};
use crate::solvers::meta::*;
use crate::solvers::methods::cg_sense::{Apply, Start};
use crate::solvers::methods::{Inputs, Record, Stat};
use crate::solvers::params::{ParamSpec, Params, stop};
use crate::solvers::space::{Space, num};

/// What the two rows share.
const ROW: SolverMeta = SolverMeta {
    name: "",
    doc: "",
    citation: "",
    family: Family::KspaceInterp,
    algorithm: gmres::GMRES,
    operator: "spirit_consistency",
    regularisers: &[],
    tier: 3,
    input_domain: Domain::Kspace,
    solve_domain: Domain::Kspace,
    output_domain: Domain::Kspace,
    trajectory: Trajectory::Cartesian,
    sampling: Sampling::WithCalibration,
    accel_limit: "none hard; with few coils the error grows with the iterations at high \
                  acceleration",
    workflows: RECONSTRUCTED,
    task: Task::Reconstruction,
    signal_model: None,
    needs_phase: PhaseNeed::Complex,
    magnitude_when: None,
    voxelwise: false,
    blank_items: false,
    coupled: &[],
    map_sets: Axis::One,
    required: &[Input::Mask],
    optional: &[],
    arrays: &[],
    outputs: &[KSPACE],
    quality: QUALITY,
    linear: false,
    convergence: Convergence::LinearSystem,
    exact_prox: true,
    draws: false,
    params: &[],
    refuse: nothing,
};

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
    let (c, n) = (i.coils, i.coils.data());
    let g = fitted(name, s, &i, p, rec)?;
    let others: Vec<f32> = i.geometry.iter().map(|v| 1.0 - v).collect();
    let free = Some((s.weights(&others)?, i.mask.1));
    let mut a = Spirit::new(s, c, g, free)?;
    let mut data = s.vector(n)?;
    s.copy(i.y.kspace()?, &mut data)?;
    s.weigh(&c, (&i.mask.0, i.mask.1), &mut data)?;
    // P (G - I) d = P G d: P d = 0.
    let mut b = s.vector(n)?;
    a.consistency(s, &data, false, &mut b)?;
    a.restrict(s, &mut b)?;
    let mut apply = |s: &S, v: &S::Vector, out: &mut S::Vector| {
        a.consistency(s, v, true, out)?;
        a.restrict(s, out)?;
        s.scale(num(-1.0), out)
    };
    s.zero(x)?;
    let start = Start {
        n,
        rule: p.rule(S::HOST)?,
        x: &mut *x,
        from_zero: true,
    };
    let gate = solve(s, p, &mut apply, &b, start)?;
    rec.gate(s, &gate)?;
    s.axpby(num(1.0), &data, num(1.0), x)?;
    // ||(G - I) x||^2 over all points, as spirit reports; the samples are held.
    a.consistency(s, x, false, &mut b)?;
    s.dot(&b, &b, rec.at(Stat::Objective))?;
    rec.put(s, Stat::DataResidual, num(0.0))?;
    rec.unreported_where_nonfinite(s, &[Stat::Residual, Stat::DataResidual])
}

/// `gmres_spirit`.
pub mod gmres_spirit {
    use super::*;

    const STOP: &[ParamSpec] = &{
        let mut p = stop(5, 1e-4, 1e-6);
        p[2].default = crate::solvers::params::Default::Int(1);
        p
    };

    pub static META: SolverMeta = SolverMeta {
        name: "gmres_spirit",
        doc: "SPIRiT as the square system P (I - G) x = 0 with the samples held, by restarted \
              GMRES: the limit of spirit_pocs where that converges, and a solution where it does \
              not. spirit solves the least squares problem, which noise disturbs less. Returns \
              coil k-space.",
        citation: "Saad and Schultz, SIAM J Sci Stat Comput 7:856 (1986); Lustig & Pauly, Magn \
                   Reson Med 64:457 (2010)",
        params: &[KERNEL, gmres::RESTART, STOP],
        refuse: |s: &Shape, p| refuse_kernel("gmres_spirit", s, p),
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

/// `bicgstab_spirit`.
pub mod bicgstab_spirit {
    use super::*;

    const STOP: &[ParamSpec] = &stop(60, 1e-4, 1e-6);

    pub static META: SolverMeta = SolverMeta {
        name: "bicgstab_spirit",
        doc: "gmres_spirit's system by BiCGSTAB: two applications of the kernels an iteration and \
              a fixed number of vectors, but its residual rises and falls. Returns coil k-space.",
        citation: "van der Vorst, SIAM J Sci Stat Comput 13:631 (1992); Lustig & Pauly, Magn \
                   Reson Med 64:457 (2010)",
        algorithm: bicgstab::BICGSTAB,
        params: &[KERNEL, STOP],
        refuse: |s: &Shape, p| refuse_kernel("bicgstab_spirit", s, p),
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
