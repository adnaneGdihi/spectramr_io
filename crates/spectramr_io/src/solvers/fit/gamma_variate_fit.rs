//! `gamma_variate_fit`: the first pass of a bolus as `A (t - t0)^alpha exp(-(t - t0) / beta)`.

use super::tofts_linear::uniform;
use super::*;
use crate::sample::args::Ty;
use crate::solvers::check::Shape;
use crate::solvers::params::{Default, Must, ParamSpec, Params};

pub static META: SolverMeta = SolverMeta {
    name: "gamma_variate_fit",
    doc: "A gamma variate A (t - t0)^alpha exp(-(t - t0) / beta), 0 before t0, per voxel of a \
          concentration series by Levenberg-Marquardt, started from the best arrival time of a \
          log-linear fit. alpha in [0.1, 20].",
    citation: "Madsen, Phys Med Biol 37:1597 (1992)",
    workflows: &[Workflow::Perfusion],
    signal_model: Some("gamma_variate"),
    coupled: &["temporal"],
    arrays: &[axis_array("time", "s", "Frame times, uniform.")],
    outputs: &[
        map("amplitude", "arbitrary"),
        map("t0", "s"),
        map("alpha", "ratio"),
        map("beta", "s"),
        RESIDUAL,
        VALID,
        lm::REASON,
        lm::ITERATIONS,
        lm::var("amplitude_var", "arbitrary"),
        lm::var("t0_var", "s^2"),
        lm::var("alpha_var", "ratio^2"),
        lm::var("beta_var", "s^2"),
    ],
    params: &[
        &[ParamSpec {
            name: "max_residual",
            ty: Ty::Number,
            default: Default::Number(0.3),
            must: Must::Above(0.0),
            doc: "A voxel is valid only below this relative residual.",
        }],
        &[lm::VARIANCE],
        &lm::STOP,
    ],
    convergence: Convergence::None,
    refuse,
    ..FIT
};

fn refuse(s: &Shape, p: &Params) -> Result<()> {
    lm::stopping("gamma_variate_fit", p)?;
    axis_len("gamma_variate_fit", s, "time", 6)?;
    let e = s.coils.grid.frames;
    if e > 2 * MAX_E {
        return Err(Error::Value(format!(
            "gamma_variate_fit: needs E <= {}; got {e}",
            2 * MAX_E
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
    let (max_iter, gtol, xtol) = lm::stopping("gamma_variate_fit", p)?;
    let time = uniform(s, &i, "gamma_variate_fit")?;
    let job = Lm {
        model: LmModel::Gamma,
        e: g.frames,
        h_w: g.plane(),
        max_iter,
        gtol,
        xtol,
        limit: p.number("max_residual")?.powi(2),
        // A bolus has not arrived in the first frames.
        floor: -1.0,
        variance: p.flag("variance")?,
    };
    // While measuring there are no times and the bounds are not read.
    let (first, last, dt) = time
        .as_ref()
        .map_or((0.0, 1.0, 1.0), |(t, dt)| (t[0], t[t.len() - 1], *dt));
    let span = last - first;
    let bounds = [
        (0.0, f64::INFINITY),
        (first - span, last),
        (0.1, 20.0),
        (0.05 * dt, span),
    ];
    let data = (None, i.y.kspace()?);
    let consts = time.map(|(t, _)| t);
    lm::solve(s, &job, &bounds, consts, data, (g, out), rec)
}
