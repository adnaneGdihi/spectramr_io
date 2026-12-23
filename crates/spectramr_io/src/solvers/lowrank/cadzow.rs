//! `cadzow`: rank projection of the Hankel matrix of a 1-D signal, iterated (Cadzow denoising).
//! The signals are the last axis of `kspace`; its coil axis stacks signals that share their poles.

use super::Ops;
use super::dense::{Hankel, Keep};
use super::project::Project;
use super::ritz::Start;
use super::sake::{self, CHOICE, EIGEN};
use super::shared::{SIGNAL, WINDOW};
use crate::core::error::{Error, Result};
use crate::sample::args::Ty;
use crate::solvers::check::Shape;
use crate::solvers::meta::*;
use crate::solvers::methods::{Inputs, Record};
use crate::solvers::params::{Default, Must, ParamSpec, Params};

const PARAMS: &[ParamSpec] = &[
    WINDOW,
    ParamSpec {
        name: "max_iter",
        ty: Ty::Int,
        default: Default::Int(10),
        must: Must::AtLeast(1.0),
        doc: "Iterations; all are run.",
    },
];

pub static META: SolverMeta = SolverMeta {
    name: "cadzow",
    doc: "Cadzow denoising of free induction decays (..., channels, 1, samples): the Hankel \
          matrix of a sum of damped exponentials has their number as its rank. Non-convex, so it \
          never reports converged.",
    citation: "Cadzow, IEEE Trans Acoust Speech Signal Process 36:49 (1988)",
    operator: "identity",
    sampling: Sampling::Any,
    accel_limit: "none: every sample is measured",
    workflows: &[Workflow::Spectroscopic],
    task: Task::Reconstruction,
    required: &[],
    outputs: &[SIGNAL],
    params: &[CHOICE, PARAMS, EIGEN],
    refuse,
    ..sake::META
};

fn hankel((coils, h, w): (usize, usize, usize), p: &Params) -> Result<Hankel> {
    let window = p.integer("window")?.map_or(w / 2, |v| v as usize);
    if h != 1 || window < 2 || window >= w {
        return Err(Error::Value(format!(
            "cadzow: signals are (channels, 1, samples) with 2 <= window < samples, got a \
             {h} x {w} plane and window {window}"
        )));
    }
    Ok(Hankel {
        coils,
        h,
        w,
        kernel: (1, window),
    })
}

fn setup(s: (usize, usize, usize), p: &Params) -> Result<(Hankel, Keep)> {
    let g = hankel(s, p)?;
    Ok((g, sake::keep("cadzow", p, &g)?))
}

fn refuse(s: &Shape, p: &Params) -> Result<()> {
    let grid = s.coils.grid;
    setup((s.coils.coils, grid.h, grid.w), p).map(|_| ())
}

pub fn run<S: Ops>(
    s: &S,
    i: Inputs<S>,
    p: &Params,
    out: &mut [S::Vector],
    rec: &Record<S>,
) -> Result<()> {
    let (c, grid) = (i.coils, i.coils.grid);
    let (g, keep) = setup((c.coils, grid.h, grid.w), p)?;
    // The window is large and the rank small: a full decomposition costs most of the call.
    let full = p.text("eigen")? == "full";
    let lift = Project::new(s, g, keep, (full, Start::Seeded), false)?;
    sake::iterate(s, &i, p, lift, &mut out[0], rec, false)
}
