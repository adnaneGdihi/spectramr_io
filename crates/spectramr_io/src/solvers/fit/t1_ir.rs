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
    needs_phase: PhaseNeed::Sign,
    magnitude_when: Some(("data", "magnitude")),
    doc: "Inversion-recovery T1: S(TI) = a + b exp(-TI/T1) per voxel, complex a and b, or on \
          magnitudes with the polarity of the first points restored. With inversion_efficiency \
          given, the two-parameter S = M0 (1 - 2 eff exp(-TI/T1) + (2 eff - 1) exp(-TR/T1)) of \
          an inversion, a readout that leaves no Mz (90 degrees, TE << T1) and recovery until \
          TR, its magnitude for magnitude data. look_locker applies T1 = T1* (-b/a - 1), for a continuous \
          low-flip-angle readout only.",
    citation: "Barral et al., Magn Reson Med 64:1057 (2010); Deichmann & Haase, J Magn Reson \
               96:608 (1992)",
    tier: 2,
    signal_model: Some("inversion_recovery"),
    arrays: &[axis_array(
        "ti",
        "ms",
        "Inversion times, at least 4 distinct, 3 with inversion_efficiency.",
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
            ParamSpec {
                name: "inversion_efficiency",
                ty: Ty::Maybe(&Ty::Number),
                default: Default::None,
                must: Must::Above(0.0),
                doc: "Fix the efficiency (at most 1) and fit M0 and T1 only; none fits it.",
            },
            ParamSpec {
                name: "tr",
                ty: Ty::Maybe(&Ty::Number),
                default: Default::None,
                must: Must::Above(0.0),
                doc: "Time between inversions, ms, of the recovery term \
                      (2 eff - 1) exp(-tr/T1); needs inversion_efficiency, and none means \
                      TR >> T1.",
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
    let efficiency = p.maybe("inversion_efficiency")?;
    let odd = match efficiency {
        Some(e) => e > 1.0 || p.flag("look_locker")?,
        None => p.maybe("tr")?.is_some(),
    };
    if odd {
        return Err(Error::Value(format!(
            "t1_ir: inversion_efficiency is at most 1 and excludes look_locker, and tr needs it; \
             got {efficiency:?}"
        )));
    }
    axis_len("t1_ir", s, "ti", if efficiency.is_some() { 3 } else { 4 })?;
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
    let efficiency = p.maybe("inversion_efficiency")?;
    let fewest = if efficiency.is_some() { 3 } else { 4 };
    let times = axis_values(s, &i, ("t1_ir", "ti"), (fewest, 0.0))?;
    let magnitude = p.text("data")? == "magnitude";
    let job = Varpro {
        e: g.frames,
        h_w: g.plane(),
        grid: p.count("grid")?,
        refine: p.count("refine")? as u32,
        constant: efficiency.is_none(),
        magnitude,
        polarity: magnitude,
        recovery: [
            efficiency.unwrap_or(0.0),
            p.maybe("tr")?.unwrap_or(f64::INFINITY),
        ],
        look_locker: p.flag("look_locker")?,
        alpha: p.number("significance")?,
        rule: VarproRule::T1,
    };
    let bounds = (p.number("t1_min")?, p.number("t1_max")?);
    varpro::solve(s, &job, times, bounds, i.y.kspace()?, out)?;
    rec.done(s)
}
