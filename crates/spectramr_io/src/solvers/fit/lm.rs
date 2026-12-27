//! The rows of the Levenberg-Marquardt engine share their parameters, outputs and the run.

use super::*;
use crate::sample::args::Ty;
use crate::solvers::params::{Default, Must, ParamSpec, Params};
use crate::solvers::space::{Norm, Op, Status, per};

/// Why a voxel is not valid: 0 valid, 1 a zero or floored sample, 2 a parameter on a bound, 3 the
/// model does not fit, 4 two frequency aliases fit alike, 5 `max_iter` reached.
pub(in crate::solvers) const REASON: OutputSpec = map("reason", "arbitrary");
/// Trial steps the voxel's fit took.
pub(in crate::solvers) const ITERATIONS: OutputSpec = map("iterations", "arbitrary");

/// A variance map, returned with `variance=True`.
pub(in crate::solvers) const fn var(name: &'static str, unit: &'static str) -> OutputSpec {
    OutputSpec {
        name,
        real: true,
        unit,
        dims: &[Dim::When("variance"), Dim::Plane],
    }
}

pub(in crate::solvers) const FLOOR: ParamSpec = ParamSpec {
    name: "eps",
    ty: Ty::Number,
    default: Default::Number(1e-6),
    must: Must::Above(0.0),
    doc: "A voxel with a sample at most eps times its peak (a zero or floored echo) is invalid.",
};

pub(in crate::solvers) const VARIANCE: ParamSpec = ParamSpec {
    name: "variance",
    ty: Ty::Bool,
    default: Default::Bool(false),
    must: Must::Any,
    doc: "Return the _var maps, |r|^2 / dof (J^T J)^-1; NaN without a degree of freedom.",
};

pub(in crate::solvers) const STOP: [ParamSpec; 3] = stop(50);

pub(in crate::solvers) const fn stop(max_iter: i64) -> [ParamSpec; 3] {
    [
        ParamSpec {
            name: "max_iter",
            ty: Ty::Int,
            default: Default::Int(max_iter),
            must: Must::AtLeast(1.0),
            doc: "Trial steps per voxel, at most 1000.",
        },
        ParamSpec {
            name: "gtol",
            ty: Ty::Number,
            default: Default::Number(1e-6),
            must: Must::Above(0.0),
            doc: "Stop when no column of J makes a larger cosine with the residual.",
        },
        ParamSpec {
            name: "xtol",
            ty: Ty::Number,
            default: Default::Number(1e-6),
            must: Must::Above(0.0),
            doc: "Stop when the step, scaled by the columns of J, is this small against theta.",
        },
    ]
}

/// `max_iter`, `gtol`, `xtol` of a row that iterates.
pub(in crate::solvers) fn stopping(method: &str, p: &Params) -> Result<(u32, f64, f64)> {
    let max_iter = p.count("max_iter")?;
    if max_iter > 1000 {
        return Err(Error::Value(format!(
            "{method}: needs max_iter <= 1000; got {max_iter}"
        )));
    }
    Ok((max_iter as u32, p.number("gtol")?, p.number("xtol")?))
}

/// Runs `job` with `lower, upper` per parameter and the model's constants (`None` while
/// measuring), deals its planes to `out` and records the item: its status is `max_iter` if any
/// voxel ran out of iterations, its iterations the most a voxel took.
pub(in crate::solvers) fn solve<S: Ops>(
    s: &S,
    job: &Lm,
    bounds: &[(f64, f64)],
    consts: Option<Vec<f64>>,
    data: (Option<&S::Weights>, &S::Vector),
    place: (crate::solvers::space::Grid, &mut [S::Vector]),
    rec: &Record<S>,
) -> Result<()> {
    let built = consts.map(|c| {
        let mut t = vec![0.0; 2 * MAX_LM];
        t.extend(c);
        t
    });
    solve_built(s, job, bounds, built, data, place, rec)
}

/// [`solve`] with the table already in one buffer, its `2 MAX_LM` slots of the bounds empty.
pub(in crate::solvers) fn solve_built<S: Ops>(
    s: &S,
    job: &Lm,
    bounds: &[(f64, f64)],
    built: Option<Vec<f64>>,
    (aux, y): (Option<&S::Weights>, &S::Vector),
    (grid, out): (crate::solvers::space::Grid, &mut [S::Vector]),
    rec: &Record<S>,
) -> Result<()> {
    let table = match built {
        Some(mut t) => {
            for (j, &(lo, hi)) in bounds.iter().enumerate() {
                (t[j], t[MAX_LM + j]) = (lo, hi);
            }
            s.held(t)?
        }
        None => s.table(job.table_len(), None)?,
    };
    let mut planes = s.vector(job.planes() * job.h_w)?;
    s.lm(job, &table, aux, y, &mut planes)?;
    s.unstack(job.h_w, &planes, out)?;
    let maps = job.model.maps();
    let ran = (&out[maps + 1], &out[maps + 2], &out[maps + 3]);
    status(s, (grid.h, grid.w), ran, rec)
}

/// The item's status, iterations and valid share from its `valid`, `reason` and `iterations` maps.
pub(in crate::solvers) fn status<S: Ops>(
    s: &S,
    plane: (usize, usize),
    (valid, why, iterations): (&S::Vector, &S::Vector, &S::Vector),
    rec: &Record<S>,
) -> Result<()> {
    rec.valid_share(s, valid, plane.0 * plane.1)?;
    let peak = s.scalars(0.0)?;
    let most = rec.at(Stat::Iterations);
    s.measure(Norm::Peak, plane, (0, 0), iterations, most)?;
    s.measure(Norm::Peak, plane, (0, 0), why, &peak)?;
    let status = rec.at(Stat::Status);
    let ran_out = num(reason::MAX_ITER - 0.5);
    s.map(Op::Gt, per(&peak), ran_out, status)?;
    // `converged` is 1 and `max_iter` 0.
    const _: () = assert!(Status::Converged as u8 == 1 && Status::MaxIter as u8 == 0);
    s.map(Op::Sub, num(1.0), per(status), status)
}
