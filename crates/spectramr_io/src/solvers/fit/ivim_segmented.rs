//! `ivim_segmented`: the diffusion coefficient above the split b-value, then the perfusion part.

use super::*;
use crate::solvers::check::Shape;
use crate::solvers::params::{Default, Must, ParamSpec, Params};

pub(super) const ARRAYS: &[ArraySpec] =
    &[axis_array("b_values", "s/mm^2", "One per volume, >= 0.")];

pub(super) const SEQUENCE: [ParamSpec; 5] = [
    number(
        "b_split",
        Default::Number(200.0),
        Must::Above(0.0),
        "At and above this b-value the perfusion part is taken as gone, s/mm^2.",
    ),
    number(
        "d_max",
        Default::Number(5e-3),
        Must::Above(0.0),
        "Largest valid d, mm^2/s.",
    ),
    number(
        "d_star_min",
        Default::Number(5e-3),
        Must::Above(0.0),
        "Smallest d_star, above d of any tissue, mm^2/s.",
    ),
    number(
        "d_star_max",
        Default::Number(0.5),
        Must::Above(0.0),
        "Largest d_star, mm^2/s.",
    ),
    max_residual(0.1, BELOW_RESIDUAL),
];

pub static META: SolverMeta = SolverMeta {
    name: "ivim_segmented",
    needs_phase: PhaseNeed::None,
    doc: "Intravoxel incoherent motion, S = S0 (f exp(-b d*) + (1 - f) exp(-b d)), in two steps: \
          d from the line through ln S at b >= b_split, then d* by a grid and golden sections with \
          S0 and f linear. A voxel with f on 0 or 1 does not determine d* and is invalid.",
    citation: "Le Bihan et al., Radiology 168:497 (1988)",
    workflows: &[Workflow::DiffusionWeighted],
    signal_model: Some("ivim"),
    coupled: &["diffusion_encoding"],
    arrays: ARRAYS,
    outputs: &[
        map("f", "ratio"),
        map("d", "mm^2/s"),
        map("d_star", "mm^2/s"),
        map("s0", "as_input"),
        RESIDUAL,
        VALID,
        lm::REASON,
        lm::ITERATIONS,
    ],
    params: &[&SEQUENCE, &[lm::FLOOR]],
    refuse,
    ..FIT
};

fn refuse(s: &Shape, p: &Params) -> Result<()> {
    shapes("ivim_segmented", s, p)
}

pub(super) fn shapes(method: &str, s: &Shape, p: &Params) -> Result<()> {
    axis_len(method, s, "b_values", 6)?;
    let e = s.coils.grid.frames;
    if e > MAX_E || p.number("d_star_min")? >= p.number("d_star_max")? {
        return Err(Error::Value(format!(
            "{method}: needs E <= {MAX_E} and d_star_min < d_star_max; got E = {e}"
        )));
    }
    Ok(())
}

pub(super) fn solve<S: Ops>(
    s: &S,
    i: &Inputs<S>,
    p: &Params,
    (method, max_iter, gtol, xtol): (&str, u32, f64, f64),
    variance: bool,
    (out, rec): (&mut [S::Vector], &Record<S>),
) -> Result<()> {
    let g = i.coils.grid;
    let b = axis_values(s, i, (method, "b_values"), (4, 0.0))?;
    let split = p.number("b_split")?;
    if let Some(b) = &b {
        let above = b.iter().filter(|&&b| b >= split).count();
        if above < 2 || b.len() - above < 4 {
            return Err(Error::Value(format!(
                "{method}: needs at least 4 b-values below b_split = {split} and 2 at or above it; \
                 got {b:?}"
            )));
        }
    }
    let d_star = (p.number("d_star_min")?, p.number("d_star_max")?);
    let consts = b.map(|b| {
        let (lo, hi) = (d_star.0.ln(), d_star.1.ln());
        let step = (hi - lo) / (IVIM_GRID - 1) as f64;
        let mut c = vec![split, d_star.0, d_star.1];
        c.extend(&b);
        for i in 0..IVIM_GRID {
            let rate = (lo + step * i as f64).exp();
            c.extend(b.iter().map(|&b| (-b * rate).exp()));
        }
        c
    });
    let job = Lm {
        model: LmModel::Ivim,
        e: g.frames,
        h_w: g.plane(),
        max_iter,
        gtol,
        xtol,
        limit: p.number("max_residual")?.powi(2),
        floor: p.number("eps")?,
        variance,
    };
    let bounds = [
        (0.0, f64::INFINITY),
        (0.0, 1.0),
        (0.0, p.number("d_max")?),
        d_star,
    ];
    let data = (None, i.y.kspace()?);
    lm::solve(s, &job, &bounds, consts, data, (g, out), rec)
}

pub fn run<S: crate::solvers::Backend>(
    s: &S,
    i: Inputs<S>,
    p: &Params,
    out: &mut [S::Vector],
    rec: &Record<S>,
) -> Result<()> {
    solve(s, &i, p, ("ivim_segmented", 0, 0.0, 0.0), false, (out, rec))
}
