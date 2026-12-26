//! `asl_buxton`: flow and arrival time from multi-delay ASL.

use super::super::fit::{RESIDUAL, VALID, axis_array, axis_len, axis_values, map};
use super::asl_cbf::{SEQUENCE, alpha};
use super::*;
use crate::core::error::Error;
use crate::solvers::check::Shape;
use crate::solvers::fit::{FIT, Lm, LmModel, MAX_ROWS, lm};
use crate::solvers::meta::*;
use crate::solvers::methods::{Inputs, Record};
use crate::solvers::params::{Default, Params, value};

pub static META: SolverMeta = SolverMeta {
    name: "asl_buxton",
    needs_phase: PhaseNeed::Sign,
    doc: "Buxton's general kinetic model fitted to difference images dM (..., E, H, W) at E \
          delays: cerebral blood flow (ml/100g/min) and arterial transit time (s). pCASL delays are \
          PLDs, PASL delays TIs. The T1 of the labelled water in tissue is t1_tissue.",
    citation: "Buxton et al., Magn Reson Med 40:383 (1998)",
    workflows: &[Workflow::Perfusion],
    coupled: &["delay"],
    arrays: &[
        axis_array("delay", "s", "PLD (pcasl) or TI (pasl) of each image."),
        ArraySpec::real("m0", 2, "Proton density image M0 of the tissue, (H, W).").per_item(),
    ],
    outputs: &[
        map("cbf", "ml/100g/min"),
        map("att", "s"),
        RESIDUAL,
        VALID,
        lm::REASON,
        lm::ITERATIONS,
        lm::var("cbf_var", "(ml/100g/min)^2"),
        lm::var("att_var", "s^2"),
    ],
    params: &[
        &SEQUENCE,
        &[
            value("t1_tissue", Default::Number(1.3), "T1 of tissue, s."),
            value(
                "max_residual",
                Default::Number(0.7),
                "A voxel is valid only below this relative residual.",
            ),
        ],
        &[lm::VARIANCE],
        &lm::STOP,
    ],
    convergence: Convergence::None,
    refuse,
    ..FIT
};

fn refuse(s: &Shape, p: &Params) -> Result<()> {
    lm::stopping("asl_buxton", p)?;
    axis_len("asl_buxton", s, "delay", 3)?;
    alpha(p)?;
    let g = s.coils.grid;
    let m0 = s.array("m0").map(|d| &d[d.len() - 2..]);
    if m0 != Some(&[g.h, g.w]) || g.frames > MAX_ROWS {
        return Err(Error::Value(format!(
            "asl_buxton: needs m0 of ({}, {}) and E <= {MAX_ROWS}; got m0 {m0:?}, E = {}",
            g.h, g.w, g.frames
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
    let (max_iter, gtol, xtol) = lm::stopping("asl_buxton", p)?;
    let delays = axis_values(s, &i, ("asl_buxton", "delay"), (3, 0.0))?;
    let pasl = p.text("labelling")? == "pasl";
    let tau = p.number("tau")?;
    let delta_max = delays.as_ref().map_or(1.0, |d| {
        d.iter().copied().fold(0.0, f64::max) + if pasl { 0.0 } else { tau }
    });
    let gain = 2.0 * alpha(p)? / p.number("partition")?;
    let consts = delays
        .map(|d| -> Result<Vec<f64>> {
            let mut c = vec![
                f64::from(u8::from(pasl)),
                tau,
                p.number("t1_blood")?,
                p.number("t1_tissue")?,
                gain,
                delta_max,
            ];
            c.extend(d);
            Ok(c)
        })
        .transpose()?;
    let job = Lm {
        model: LmModel::Buxton,
        e: g.frames,
        h_w: g.plane(),
        max_iter,
        gtol,
        xtol,
        limit: p.number("max_residual")?.powi(2),
        // A voxel before the bolus arrives has samples of 0.
        floor: -1.0,
        variance: p.flag("variance")?,
    };
    // cbf from -12 to 300 ml/100g/min.
    let bounds = [(-0.002, 0.05), (0.0, delta_max)];
    let m0 = i
        .real("m0")
        .ok_or_else(|| Error::Value("asl_buxton: requires the array m0".into()))?;
    lm::solve(
        s,
        &job,
        &bounds,
        consts,
        (Some(m0.0), i.y.kspace()?),
        (g, out),
        rec,
    )
}
