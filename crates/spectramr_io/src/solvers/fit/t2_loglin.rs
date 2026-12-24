//! `t2_loglin`: `|S| = S0 exp(-TE / T2)` by the weighted fit of its logarithm.

use super::*;
use crate::sample::args::Ty;
use crate::solvers::check::Shape;
use crate::solvers::params::{Default, Must, ParamSpec, Params};

pub static META: SolverMeta = SolverMeta {
    name: "t2_loglin",
    needs_phase: PhaseNeed::None,
    doc: "Mono-exponential T2 (or T2*) of the magnitude: ln|S| = ln S0 - TE/T2, weights |S|^2, \
          re-solved once with the fitted signal's weights. Biased near the Rician floor.",
    citation: "Salvador et al., Hum Brain Mapp 24:144 (2005)",
    arrays: &[axis_array("te", "ms", "Echo times, at least 2 distinct.")],
    outputs: &[
        map("t2", "ms"),
        map("r2", "1/ms"),
        map("s0", "as_input"),
        RESIDUAL,
        VALID,
    ],
    params: &[&[
        ParamSpec {
            name: "floor",
            ty: Ty::Number,
            default: Default::Number(0.0),
            must: Must::AtLeast(0.0),
            doc: "Noise level: echoes with |S| < 3 floor get weight 0; 0 keeps all.",
        },
        ParamSpec {
            name: "eps",
            ty: Ty::Number,
            default: Default::Number(1e-6),
            must: Must::Above(0.0),
            doc: "The signal is floored at eps times the voxel's peak before the logarithm.",
        },
    ]],
    refuse,
    ..FIT
};

fn refuse(s: &Shape, _: &Params) -> Result<()> {
    axis_len("t2_loglin", s, "te", 2)
}

pub fn run<S: crate::solvers::Backend>(
    s: &S,
    i: Inputs<S>,
    p: &Params,
    out: &mut [S::Vector],
    rec: &Record<S>,
) -> Result<()> {
    let g = i.coils.grid;
    let te = axis_values(s, &i, ("t2_loglin", "te"), (2, 0.0))?;
    let x = te.map(|te| te.iter().flat_map(|&t| [1.0, -t]).collect::<Vec<_>>());
    let job = Linfit {
        e: g.frames,
        p: 2,
        h_w: g.plane(),
        rule: Rule::T2,
        signal_weights: true,
        reweight: 1,
        eps_abs: 0.0,
        eps_rel: p.number("eps")?,
        floor: p.number("floor")?,
    };
    let x = s.table(2 * g.frames, x.as_deref())?;
    let mut planes = s.vector(job.planes() * g.plane())?;
    s.linfit(&job, &x, i.y.kspace()?, &mut planes)?;
    s.unstack(g.plane(), &planes, out)?;
    rec.done(s)
}
