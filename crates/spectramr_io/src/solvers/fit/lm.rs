//! The rows of the Levenberg-Marquardt engine share their stopping parameters and the run.

use super::*;
use crate::sample::args::Ty;
use crate::solvers::params::{Default, Must, ParamSpec, Params};

pub(super) const STOP: [ParamSpec; 3] = [
    ParamSpec {
        name: "max_iter",
        ty: Ty::Int,
        default: Default::Int(50),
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
];

/// `max_iter`, `gtol`, `xtol` of a row that iterates.
pub(super) fn stopping(method: &str, p: &Params) -> Result<(u32, f64, f64)> {
    let max_iter = p.count("max_iter")?;
    if max_iter > 1000 {
        return Err(Error::Value(format!(
            "{method}: needs max_iter <= 1000; got {max_iter}"
        )));
    }
    Ok((max_iter as u32, p.number("gtol")?, p.number("xtol")?))
}

/// Runs `job` with `lower, upper` per parameter and the model's constants (`None` while
/// measuring), dealing its planes to `out`.
pub(super) fn solve<S: Ops>(
    s: &S,
    job: &Lm,
    bounds: &[(f64, f64)],
    consts: Option<Vec<f64>>,
    aux: Option<&S::Weights>,
    y: &S::Vector,
    out: &mut [S::Vector],
) -> Result<()> {
    let built = consts.map(|c| {
        let mut t = vec![0.0; 2 * MAX_LM];
        for (j, &(lo, hi)) in bounds.iter().enumerate() {
            (t[j], t[MAX_LM + j]) = (lo, hi);
        }
        t.extend(c);
        t
    });
    let table = s.table(job.table_len(), built.as_deref())?;
    let mut planes = s.vector(job.planes() * job.h_w)?;
    s.lm(job, &table, aux, y, &mut planes)?;
    s.unstack(job.h_w, &planes, out)
}
