//! `asl_cbf`: single-delay arterial spin labelling by the consensus formula.

use super::super::fit::{VALID, axis_array, axis_len, map};
use super::*;
use crate::core::error::Error;
use crate::sample::args::Ty;
use crate::solvers::check::Shape;
use crate::solvers::fit::FIT;
use crate::solvers::meta::*;
use crate::solvers::methods::{Inputs, Record};
use crate::solvers::params::{Default, Must, ParamSpec, Params, value};

pub(super) const LABELLING: &[&str] = &["pcasl", "pasl"];

const fn number(name: &'static str, default: f64, must: Must, doc: &'static str) -> ParamSpec {
    ParamSpec {
        name,
        ty: Ty::Number,
        default: Default::Number(default),
        must,
        doc,
    }
}

/// What both ASL rows need of the labelling.
pub(super) const SEQUENCE: [ParamSpec; 5] = [
    ParamSpec {
        name: "labelling",
        ty: Ty::Text,
        default: Default::Required,
        must: Must::OneOf(LABELLING),
        doc: "pcasl (also CASL) or pasl.",
    },
    value(
        "tau",
        Default::Required,
        "Label duration of pCASL, or the bolus duration TI1 of PASL (QUIPSS II), s.",
    ),
    value(
        "t1_blood",
        Default::Required,
        "T1 of arterial blood at the field of the scan, s (1.35 at 1.5 T, 1.65 at 3 T).",
    ),
    number(
        "alpha",
        0.0,
        Must::AtLeast(0.0),
        "Labelling efficiency; 0 takes the consensus 0.85 (pcasl) or 0.98 (pasl).",
    ),
    value(
        "partition",
        Default::Number(0.9),
        "Tissue-blood partition coefficient lambda, ml/g.",
    ),
];

/// The labelling efficiency, the consensus value of the labelling where 0 was given.
pub(super) fn alpha(p: &Params) -> Result<f64> {
    let given = p.number("alpha")?;
    let pasl = p.text("labelling")? == "pasl";
    match given {
        a if a > 1.0 => Err(Error::Value(format!("asl: needs alpha <= 1; got {a}"))),
        a if a > 0.0 => Ok(a),
        _ if pasl => Ok(0.98),
        _ => Ok(0.85),
    }
}

pub static META: SolverMeta = SolverMeta {
    name: "asl_cbf",
    needs_phase: PhaseNeed::Sign,
    doc: "Cerebral blood flow of single-delay ASL (ml/100g/min): pCASL 6000 lambda dM e^(PLD/T1b) \
          / (2 alpha T1b M0 (1 - e^(-tau/T1b))), PASL 6000 lambda dM e^(TI/T1b) / (2 alpha TI1 \
          M0). dM is the mean control less the mean label image, or the mean of difference images.",
    citation: "Alsop et al., Magn Reson Med 73:102 (2015)",
    workflows: &[Workflow::Perfusion],
    coupled: &["delay"],
    arrays: &[
        axis_array(
            "label",
            "ratio",
            "1 per control image and -1 per label image; all 1 for difference images.",
        ),
        ArraySpec::real("m0", 2, "Proton density image M0 of the tissue, (H, W).").per_item(),
    ],
    outputs: &[map("cbf", "ml/100g/min"), VALID],
    params: &[
        &SEQUENCE,
        &[
            value(
                "delay",
                Default::Required,
                "PLD of pcasl, or TI of pasl, s.",
            ),
            number(
                "m0_tr",
                0.0,
                Must::AtLeast(0.0),
                "Repetition time of the M0 image, s: M0 is divided by 1 - e^(-m0_tr/t1_tissue). \
                 0 takes it as fully relaxed.",
            ),
            value(
                "t1_tissue",
                Default::Number(1.3),
                "T1 of tissue for m0_tr, s.",
            ),
        ],
    ],
    refuse,
    ..FIT
};

fn refuse(s: &Shape, p: &Params) -> Result<()> {
    axis_len("asl_cbf", s, "label", 1)?;
    let g = s.coils.grid;
    let m0 = s.array("m0").map(|d| &d[d.len() - 2..]);
    alpha(p)?;
    let delay = p.number("delay")?;
    if m0 != Some(&[g.h, g.w]) || p.text("labelling")? == "pasl" && delay < p.number("tau")? {
        return Err(Error::Value(format!(
            "asl_cbf: needs m0 of ({}, {}) and, for pasl, delay (TI) >= tau (TI1); got m0 {m0:?}, \
             delay {delay}",
            g.h, g.w
        )));
    }
    Ok(())
}

pub fn run<S: crate::solvers::Backend>(
    s: &S,
    i: Inputs<S>,
    p: &Params,
    out: &mut [S::Vector],
    rec: &Record<S>,
) -> Result<()> {
    let g = i.coils.grid;
    let e = g.frames;
    let label = i
        .real("label")
        .ok_or_else(|| Error::Value("asl_cbf: requires the array label".into()))?;
    let label = s.host(label.0)?;
    let table = label
        .map(|l| -> Result<Vec<f64>> {
            let (plus, minus) = l.iter().fold((0, 0), |(a, b), &v| match v {
                1.0 => (a + 1, b),
                -1.0 => (a, b + 1),
                _ => (a, b),
            });
            if plus + minus != l.len() || plus == 0 {
                return Err(Error::Value(format!(
                    "asl_cbf: label must hold 1 and -1 with at least one 1; got {l:?}"
                )));
            }
            let mut t: Vec<f64> = l
                .iter()
                .map(|&v| v / if v > 0.0 { plus as f64 } else { minus as f64 })
                .collect();
            t.resize(2 * l.len(), 0.0);
            Ok(t)
        })
        .transpose()?;
    let (t1b, tau, delay) = (p.number("t1_blood")?, p.number("tau")?, p.number("delay")?);
    let pasl = p.text("labelling")? == "pasl";
    let m0_tr = p.number("m0_tr")?;
    let recovery = match m0_tr > 0.0 {
        true => 1.0 - (-m0_tr / p.number("t1_tissue")?).exp(),
        false => 1.0,
    };
    let bolus = match pasl {
        true => tau,
        false => t1b * (1.0 - (-tau / t1b).exp()),
    };
    let scale = 6000.0 * p.number("partition")? * (delay / t1b).exp() * recovery
        / (2.0 * alpha(p)? * bolus);
    let job = Formula {
        rule: Rule::Ratio,
        e,
        coils: 1,
        h_w: g.plane(),
        scale,
        per_voxel: true,
        magnitude: false,
        len: 2 * e,
    };
    let table = s.table(job.len, table.as_deref())?;
    let m0 = i
        .real("m0")
        .ok_or_else(|| Error::Value("asl_cbf: requires the array m0".into()))?;
    let mut planes = s.vector(job.planes() * g.plane())?;
    s.formula(&job, &table, Some(m0.0), i.y.kspace()?, &mut planes)?;
    s.unstack(g.plane(), &planes, out)?;
    rec.done(s)
}
