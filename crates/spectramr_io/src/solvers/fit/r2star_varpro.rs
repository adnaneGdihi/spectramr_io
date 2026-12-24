//! `r2star_varpro`: `|S| = s0 exp(-TE R2*) [+ floor]` by variable projection.

use super::varpro::{self, SEARCH};
use super::*;
use crate::sample::args::Ty;
use crate::solvers::check::Shape;
use crate::solvers::params::value;
use crate::solvers::params::{Default, Must, ParamSpec, Params};

pub static META: SolverMeta = SolverMeta {
    name: "r2star_varpro",
    needs_phase: PhaseNeed::None,
    doc: "Mono-exponential R2* (or R2) of the magnitude, with an optional constant floor, by \
          variable projection over a grid of time constants. No field map and no complex model.",
    citation: "Golub & Pereyra, Inverse Problems 19:R1 (2003)",
    signal_model: Some("monoexp_decay"),
    arrays: &[axis_array("te", "ms", "Echo times.")],
    outputs: &[
        map("r2star", "1/ms"),
        map("t2star", "ms"),
        map("s0", "as_input"),
        map("floor", "as_input"),
        RESIDUAL,
        VALID,
    ],
    params: &[
        &[
            ParamSpec {
                name: "floor",
                ty: Ty::Bool,
                default: Default::Bool(false),
                must: Must::Any,
                doc: "Fit a constant beside the decay; it needs 3 echoes.",
            },
            value(
                "t2star_min",
                Default::Number(0.5),
                "Smallest time constant searched, ms.",
            ),
            value(
                "t2star_max",
                Default::Number(1e4),
                "Largest time constant searched, ms.",
            ),
        ],
        &SEARCH,
    ],
    refuse,
    ..FIT
};

fn refuse(s: &Shape, p: &Params) -> Result<()> {
    let least = 2 + usize::from(p.flag("floor")?);
    axis_len("r2star_varpro", s, "te", least)?;
    varpro::refuse("r2star_varpro", s, p, ("t2star_min", "t2star_max"))
}

pub fn run<S: crate::solvers::Backend>(
    s: &S,
    i: Inputs<S>,
    p: &Params,
    out: &mut [S::Vector],
    rec: &Record<S>,
) -> Result<()> {
    let g = i.coils.grid;
    let constant = p.flag("floor")?;
    let least = 2 + usize::from(constant);
    let times = axis_values(s, &i, ("r2star_varpro", "te"), (least, 0.0))?;
    let job = Varpro {
        e: g.frames,
        h_w: g.plane(),
        grid: p.count("grid")?,
        refine: p.count("refine")? as u32,
        constant,
        magnitude: true,
        polarity: false,
        look_locker: false,
        alpha: p.number("significance")?,
        rule: VarproRule::R2Star,
        recovery: [0.0, f64::INFINITY],
    };
    let bounds = (p.number("t2star_min")?, p.number("t2star_max")?);
    varpro::solve(s, &job, times, bounds, i.y.kspace()?, out)?;
    rec.done(s)
}
