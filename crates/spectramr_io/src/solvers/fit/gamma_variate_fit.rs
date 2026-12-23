//! `gamma_variate_fit`: the first pass of a bolus as `A (t - t0)^alpha exp(-(t - t0) / beta)`.

use super::tofts_linear::uniform;
use super::*;
use crate::sample::args::Ty;
use crate::solvers::check::Shape;
use crate::solvers::params::{Default, Must, ParamSpec, Params};

pub static META: SolverMeta = SolverMeta {
    name: "gamma_variate_fit",
    doc: "A gamma variate A (t - t0)^alpha exp(-(t - t0) / beta), 0 before t0, per voxel of a \
          concentration series by Levenberg-Marquardt from the seven best matching curves of a table \
          of arrival times and shapes, the best result kept. alpha in [0.1, 20].",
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

/// The start table: per arrival in half frames, `alpha` and `beta`, the gamma variate of peak 1
/// normalised to unit length, with its norm; a curve that is 0 on every frame stays 0.
fn curves(t: &[f64], dt: f64) -> Vec<f64> {
    let e = t.len();
    let (first, widest) = (0.5 * dt, (t[e - 1] - t[0]) / 6.0);
    let step = (widest / first).powf(1.0 / (GAMMA_BETAS - 1) as f64);
    let mut out = Vec::with_capacity(gamma_atoms(e) * (4 + e));
    for half in 0..2 * e {
        let t0 = t[0] - dt + 0.5 * dt * half as f64;
        for alpha in GAMMA_ALPHA {
            for b in 0..GAMMA_BETAS {
                let beta = first * step.powi(b as i32);
                let curve = t.iter().map(|&t| {
                    let u = (t - t0) / (alpha * beta);
                    match u > 0.0 {
                        true => (alpha * (1.0 + u.ln() - u)).exp(),
                        false => 0.0,
                    }
                });
                let at = out.len() + 4;
                out.extend([t0, alpha, beta, 0.0]);
                out.extend(curve);
                let norm = out[at..].iter().map(|v| v * v).sum::<f64>().sqrt();
                if norm > 1e-6 {
                    out[at - 1] = norm;
                    out[at..].iter_mut().for_each(|v| *v /= norm);
                } else {
                    out[at - 1] = 1.0;
                    out[at..].fill(0.0);
                }
            }
        }
    }
    out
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
    let consts = time.map(|(mut t, dt)| {
        let atoms = curves(&t, dt);
        t.extend(atoms);
        t
    });
    lm::solve(s, &job, &bounds, consts, data, (g, out), rec)
}
