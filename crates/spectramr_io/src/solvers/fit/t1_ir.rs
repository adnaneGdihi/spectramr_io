//! `t1_ir`: `S(TI) = a + b exp(-TI / T1)` by variable projection (Barral's RD-NLS and, for
//! magnitudes, its polarity restoration).

use super::varpro::{self, SEARCH};
use super::*;
use crate::sample::args::Ty;
use crate::solvers::check::Shape;
use crate::solvers::params::value;
use crate::solvers::params::{Default, Must, ParamSpec, Params};

pub static META: SolverMeta = SolverMeta {
    name: "t1_ir",
    doc: "Inversion-recovery T1: S(TI) = a + b exp(-TI/T1) per voxel, complex a and b, or on \
          magnitudes with the polarity of the first points restored. look_locker applies T1 = \
          T1* (-b/a - 1), for a continuous low-flip-angle readout only.",
    citation: "Barral et al., Magn Reson Med 64:1057 (2010); Deichmann & Haase, J Magn Reson \
               96:608 (1992)",
    tier: 2,
    signal_model: Some("inversion_recovery"),
    arrays: &[axis_array(
        "ti",
        "ms",
        "Inversion times, at least 4 distinct.",
    )],
    outputs: &[
        map("t1", "ms"),
        OutputSpec {
            name: "a",
            real: false,
            unit: "as_input",
            dims: &[Dim::Plane],
        },
        OutputSpec {
            name: "b",
            real: false,
            unit: "as_input",
            dims: &[Dim::Plane],
        },
        map("inversion_efficiency", "ratio"),
        RESIDUAL,
        VALID,
    ],
    params: &[
        &[
            ParamSpec {
                name: "data",
                ty: Ty::Text,
                default: Default::Required,
                must: Must::OneOf(&["complex", "magnitude"]),
                doc: "complex: phased images; magnitude: |S|, the signs of the first points found.",
            },
            ParamSpec {
                name: "look_locker",
                ty: Ty::Bool,
                default: Default::Bool(false),
                must: Must::Any,
                doc: "Report the Look-Locker corrected T1.",
            },
            value(
                "t1_min",
                Default::Number(1.0),
                "Smallest time constant searched, ms.",
            ),
            value(
                "t1_max",
                Default::Number(5000.0),
                "Largest time constant searched, ms.",
            ),
        ],
        &SEARCH,
    ],
    refuse,
    ..FIT
};

fn refuse(s: &Shape, p: &Params) -> Result<()> {
    axis_len("t1_ir", s, "ti", 4)?;
    varpro::refuse("t1_ir", s, p, ("t1_min", "t1_max"))
}

pub fn run<S: crate::solvers::Backend>(
    s: &S,
    i: Inputs<S>,
    p: &Params,
    out: &mut [S::Vector],
    rec: &Record<S>,
) -> Result<()> {
    let g = i.coils.grid;
    let times = axis_values(s, &i, ("t1_ir", "ti"), (4, 0.0))?;
    let magnitude = p.text("data")? == "magnitude";
    let job = Varpro {
        e: g.frames,
        h_w: g.plane(),
        grid: p.count("grid")?,
        refine: p.count("refine")? as u32,
        constant: true,
        magnitude,
        polarity: magnitude,
        look_locker: p.flag("look_locker")?,
        alpha: p.number("significance")?,
        rule: VarproRule::T1,
    };
    let bounds = (p.number("t1_min")?, p.number("t1_max")?);
    varpro::solve(s, &job, times, bounds, i.y.kspace()?, out)?;
    rec.done(s)
}
