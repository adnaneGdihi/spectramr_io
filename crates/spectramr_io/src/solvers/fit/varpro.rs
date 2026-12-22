//! The variable-projection rows share their grid: the host-built tables and the run.

use super::*;
use crate::sample::args::Ty;
use crate::solvers::params::{Default, Must, ParamSpec, Params};

/// The search of the time constant; `name` and the defaults are the row's own.
pub(super) const fn bound(name: &'static str, default: f64, doc: &'static str) -> ParamSpec {
    ParamSpec {
        name,
        ty: Ty::Number,
        default: Default::Number(default),
        must: Must::Above(0.0),
        doc,
    }
}

pub(super) const SEARCH: [ParamSpec; 3] = [
    ParamSpec {
        name: "significance",
        ty: Ty::Number,
        default: Default::Number(0.01),
        must: Must::Above(0.0),
        doc: "A voxel is valid only if the time constant beats a constant, and both bounds, at \
              this level of an F test; 1 disables it.",
    },
    ParamSpec {
        name: "grid",
        ty: Ty::Int,
        default: Default::Int(256),
        must: Must::AtLeast(8.0),
        doc: "Log-spaced time constants scored before the refinement, at most 4096.",
    },
    ParamSpec {
        name: "refine",
        ty: Ty::Int,
        default: Default::Int(24),
        must: Must::AtLeast(0.0),
        doc: "Golden-section steps around the best of them, at most 64.",
    },
];

/// `E <= 64`, the grid's bounds in order and its sizes bounded.
pub(super) fn refuse(
    method: &str,
    s: &crate::solvers::check::Shape,
    p: &Params,
    (lo, hi): (&str, &str),
) -> Result<()> {
    let (e, grid, refine) = (s.coils.grid.frames, p.count("grid")?, p.count("refine")?);
    let ordered = p.number(lo)? < p.number(hi)? && p.number("significance")? <= 1.0;
    if e > MAX_E || grid > 4096 || refine > 64 || !ordered {
        return Err(Error::Value(format!(
            "{method}: needs E <= {MAX_E}, grid <= 4096, refine <= 64, significance <= 1 and {lo} < {hi}; got E = \
             {e}, grid = {grid}, refine = {refine}, [{}, {}]",
            p.number(lo)?,
            p.number(hi)?
        )));
    }
    Ok(())
}

/// `t[E]` sorted, `order[E]`, `grid[G]` and the unit bases `(G, E)` of `exp(-t / T)`.
fn tables(times: &[f64], job: &Varpro, (lo, hi): (f64, f64)) -> Vec<f64> {
    let mut order: Vec<usize> = (0..job.e).collect();
    order.sort_by(|&a, &b| times[a].total_cmp(&times[b]));
    let t: Vec<f64> = order.iter().map(|&k| times[k]).collect();
    let step = (hi / lo).ln() / (job.grid - 1) as f64;
    let grid: Vec<f64> = (0..job.grid)
        .map(|g| lo * (step * g as f64).exp())
        .collect();
    let mut out = t.clone();
    out.extend(order.iter().map(|&k| k as f64));
    out.extend(&grid);
    for &time in &grid {
        let mut q: Vec<f64> = t.iter().map(|t| (-t / time).exp()).collect();
        if job.constant {
            let mean = q.iter().sum::<f64>() / job.e as f64;
            q.iter_mut().for_each(|q| *q -= mean);
        }
        let size = q.iter().map(|q| q * q).sum::<f64>().sqrt();
        let scale = if size > 0.0 { 1.0 / size } else { 0.0 };
        out.extend(q.iter().map(|q| q * scale));
    }
    out
}

/// Fits `job` over the times `times` (`None` while measuring) between the bounds.
pub(super) fn solve<S: Ops>(
    s: &S,
    job: &Varpro,
    times: Option<Vec<f64>>,
    bounds: (f64, f64),
    y: &S::Vector,
    out: &mut [S::Vector],
) -> Result<()> {
    let built = times.map(|t| tables(&t, job, bounds));
    let table = s.table(job.table_len(), built.as_deref())?;
    let mut planes = s.vector(job.planes() * job.h_w)?;
    s.varpro(job, &table, y, &mut planes)?;
    s.unstack(job.h_w, &planes, out)
}
