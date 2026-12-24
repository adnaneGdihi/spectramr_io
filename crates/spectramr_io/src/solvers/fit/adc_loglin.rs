//! `adc_loglin`: `|S| = S0 exp(-b ADC)`, gan_mri's `adc_monoexp` and `fit_adc_loglinear`.

use super::*;
use crate::sample::args::Ty;
use crate::solvers::check::Shape;
use crate::solvers::params::{Default, Must, ParamSpec, Params};

pub static META: SolverMeta = SolverMeta {
    name: "adc_loglin",
    needs_phase: PhaseNeed::None,
    doc: "Apparent diffusion coefficient of the magnitude: ln|S| = ln S0 - b ADC, unweighted as \
          gan_mri's fit_adc_loglinear, or weighted by |S|^2 and re-solved once.",
    citation: "Stejskal & Tanner, J Chem Phys 42:288 (1965)",
    workflows: &[Workflow::DiffusionWeighted],
    signal_model: Some("adc_monoexp"),
    coupled: &["diffusion_encoding"],
    arrays: &[axis_array(
        "b_values",
        "s/mm^2",
        "Diffusion weightings, >= 0, at least 2 distinct.",
    )],
    outputs: &[
        map("adc", "mm^2/s"),
        map("s0", "as_input"),
        map("log_s0", "ratio"),
        RESIDUAL,
        VALID,
    ],
    params: &[&[
        ParamSpec {
            name: "weighting",
            ty: Ty::Text,
            default: Default::Text("none"),
            must: Must::OneOf(&["none", "signal"]),
            doc: "none, or signal: |S|^2, re-solved once with the fitted signal's.",
        },
        ParamSpec {
            name: "eps",
            ty: Ty::Number,
            default: Default::Number(1e-6),
            must: Must::Above(0.0),
            doc: "The signal is floored at eps before the logarithm.",
        },
    ]],
    refuse,
    ..FIT
};

fn refuse(s: &Shape, _: &Params) -> Result<()> {
    axis_len("adc_loglin", s, "b_values", 2)
}

pub fn run<S: crate::solvers::Backend>(
    s: &S,
    i: Inputs<S>,
    p: &Params,
    out: &mut [S::Vector],
    rec: &Record<S>,
) -> Result<()> {
    let g = i.coils.grid;
    let b = axis_values(s, &i, ("adc_loglin", "b_values"), (2, 0.0))?;
    let x = b.map(|b| b.iter().flat_map(|&b| [1.0, -b]).collect::<Vec<_>>());
    let signal = p.text("weighting")? == "signal";
    let job = Linfit {
        e: g.frames,
        p: 2,
        h_w: g.plane(),
        rule: Rule::Adc,
        signal_weights: signal,
        reweight: u32::from(signal),
        eps_abs: p.number("eps")?,
        eps_rel: 0.0,
        floor: 0.0,
    };
    let x = s.table(2 * g.frames, x.as_deref())?;
    let mut planes = s.vector(job.planes() * g.plane())?;
    s.linfit(&job, &x, i.y.kspace()?, &mut planes)?;
    s.unstack(g.plane(), &planes, out)?;
    rec.done(s)
}
