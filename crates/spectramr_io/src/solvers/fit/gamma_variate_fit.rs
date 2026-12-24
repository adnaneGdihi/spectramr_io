//! `gamma_variate_fit`: the first pass of a bolus as `A (t - t0)^alpha exp(-(t - t0) / beta)`.

use super::tofts_linear::uniform;
use super::*;
use crate::core::scoped_par::{threads_for, try_for_each_owned};
use crate::solvers::check::Shape;
use crate::solvers::params::Params;

pub static META: SolverMeta = SolverMeta {
    name: "gamma_variate_fit",
    needs_phase: PhaseNeed::Sign,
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
        &[max_residual(0.3, BELOW_RESIDUAL)],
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
    if e > MAX_ROWS {
        return Err(Error::Value(format!(
            "gamma_variate_fit: needs E <= {MAX_ROWS}; got {e}"
        )));
    }
    Ok(())
}

/// The constants of [`LmModel::Gamma`] behind the slots of the bounds: the number of curves, the
/// times and the start table, per arrival in half frames, `alpha` and `beta` the gamma variate of
/// peak 1 normalised to unit length, with its norm; a curve that is 0 on every frame stays 0.
fn constants(t: &[f64], dt: f64, len: usize, threads: usize) -> Result<Vec<f64>> {
    let e = t.len();
    let (first, widest) = (0.5 * dt, (t[e - 1] - t[0]) / 6.0);
    let step = (widest / first).powf(1.0 / (GAMMA_BETAS - 1) as f64);
    let mut out = vec![0.0; 2 * MAX_LM + len];
    out[2 * MAX_LM] = gamma_atoms(e) as f64;
    let (times, table) = out[2 * MAX_LM + 1..].split_at_mut(e);
    times.copy_from_slice(t);
    let row = 4 + e;
    let arrivals: Vec<_> = table
        .chunks_mut(GAMMA_ALPHA.len() * GAMMA_BETAS * row)
        .enumerate()
        .collect();
    let threads = threads_for(8 * len, threads);
    try_for_each_owned(arrivals, threads, |(half, rows)| {
        let t0 = t[0] - dt + 0.5 * dt * half as f64;
        for (i, atom) in rows.chunks_exact_mut(row).enumerate() {
            let alpha = GAMMA_ALPHA[i / GAMMA_BETAS];
            let beta = first * step.powi((i % GAMMA_BETAS) as i32);
            let (head, curve) = atom.split_at_mut(4);
            for (v, &t) in curve.iter_mut().zip(t) {
                let u = (t - t0) / (alpha * beta);
                *v = match u > 0.0 {
                    true => (alpha * (1.0 + u.ln() - u)).exp(),
                    false => 0.0,
                };
            }
            let norm = curve.iter().map(|v| v * v).sum::<f64>().sqrt();
            let held = norm > 1e-6;
            head.copy_from_slice(&[t0, alpha, beta, if held { norm } else { 1.0 }]);
            match held {
                true => curve.iter_mut().for_each(|v| *v /= norm),
                false => curve.fill(0.0),
            }
        }
        Ok::<_, Error>(())
    })?;
    Ok(out)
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
    let built = time
        .map(|(t, dt)| constants(&t, dt, job.table_len() - 2 * MAX_LM, s.build_threads()))
        .transpose()?;
    lm::solve_built(s, &job, &bounds, built, data, (g, out), rec)
}
