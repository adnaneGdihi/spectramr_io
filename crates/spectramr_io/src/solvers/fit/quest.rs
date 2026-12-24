//! `quest`: the time-domain fit of a metabolite basis set, with the broad background removed by
//! the "Subtract" approach.

use super::lcm::{
    self, BASIS, CRLB, Lcm, Mixtures, SHARED,
    background::{self, Model},
    per_signal, prior, table,
};
use super::*;
use crate::solvers::check::Shape;
use crate::solvers::params::{Params, int};
use Dim::{Coupled, Plane, When};

pub static META: SolverMeta = SolverMeta {
    name: "quest",
    needs_phase: PhaseNeed::Complex,
    doc: "A free induction decay as exp(i phi) sum_m a_m b_m(t) exp((2 pi i s_m - pi d_m) t), b_m \
          a basis of simulated or measured metabolite signals, by bounded nonlinear least squares \
          per voxel, a_m >= 0. With subtract_background a first fit without the first n_truncate \
          samples is taken from the data, what is left is modelled by background_rank damped \
          exponentials (HSVD) and subtracted, and the fit is repeated on every sample; baseline \
          is that model, in time. crlb is the Cramer-Rao standard deviation (K, 3): amount, \
          shift (Hz), broadening (Hz), without the background's own uncertainty.",
    citation: "Ratiney et al., NMR Biomed 18:1 (2005)",
    workflows: &[Workflow::Spectroscopic],
    signal_model: Some("mrs_lorentzian"),
    coupled: &["spectral"],
    arrays: &[BASIS],
    outputs: &[
        per_signal("amplitudes", "as_input"),
        per_signal("shifts_hz", "Hz"),
        per_signal("broadenings_hz", "Hz"),
        CRLB,
        map("phase_rad", "rad"),
        RESIDUAL,
        VALID,
        lm::REASON,
        lm::ITERATIONS,
        OutputSpec {
            name: "baseline",
            real: false,
            unit: "as_input",
            dims: &[When("subtract_background"), Coupled, Plane],
        },
    ],
    params: &[
        &SHARED,
        &[
            prior(
                "shift_sd",
                0.0,
                "Prior deviation of a metabolite's shift from the mean shift, Hz; 0: none.",
            ),
            prior(
                "broadening_sd",
                0.0,
                "Prior deviation of a metabolite's broadening from the mean, Hz; 0: none.",
            ),
            int(
                "n_truncate",
                0,
                0.0,
                "First samples left out: of the fit, or with subtract_background of its first \
                 pass only. They hold the broad background.",
            ),
            ParamSpec {
                name: "subtract_background",
                ty: Ty::Bool,
                default: Default::Bool(false),
                must: Must::Any,
                doc: "Model what the truncated fit leaves and take it from the data.",
            },
            int(
                "background_rank",
                10,
                1.0,
                "Damped exponentials of the background.",
            ),
            int(
                "background_points",
                128,
                8.0,
                "First samples the background is modelled on, at most 256.",
            ),
            max_residual(0.5, BELOW_RESIDUAL),
        ],
        &lm::STOP,
    ],
    convergence: Convergence::None,
    refuse,
    ..FIT
};

fn refuse(s: &Shape, p: &Params) -> Result<()> {
    lcm::shaped("quest", s, p)?;
    let (n, k) = (s.coils.grid.frames, s.array("basis").map_or(0, |b| b[0]));
    let skip = p.count("n_truncate")?;
    if n < skip + 3 * k + 2 {
        return Err(Error::Value(format!(
            "quest: {n} samples without the first {skip} are too few for {k} basis signals"
        )));
    }
    if p.flag("subtract_background")? {
        let m = background(p)?;
        if skip == 0 || m.points > n.min(256) || m.points < 4 * m.rank {
            return Err(Error::Value(format!(
                "quest: subtract_background needs n_truncate >= 1 and 4 background_rank <= \
                 background_points <= min(N, 256); got n_truncate {skip}, background_rank {}, \
                 background_points {} and N {n}",
                m.rank, m.points
            )));
        }
    }
    Ok(())
}

fn background(p: &Params) -> Result<Model> {
    Ok(Model {
        points: p.count("background_points")?,
        rank: p.count("background_rank")?,
    })
}

pub fn run<S: Mixtures>(
    s: &S,
    i: Inputs<S>,
    p: &Params,
    out: &mut [S::Vector],
    rec: &Record<S>,
) -> Result<()> {
    let (g, y) = (i.coils.grid, i.y.kspace()?);
    let (max_iter, gtol, xtol) = lm::stopping("quest", p)?;
    let subtract = p.flag("subtract_background")?;
    let job = Lcm {
        n: g.frames,
        skip: p.count("n_truncate")?,
        k: i.complex("basis").map_or(0, |b| b.1[0]),
        window: None,
        h_w: g.plane(),
        dt: p.number("dt")?,
        reach: p.number("shift_max")?,
        widest: p.number("broadening_max")?,
        sd: [p.number("shift_sd")?, p.number("broadening_sd")?, 0.0],
        max_iter,
        gtol,
        xtol,
        limit: p.number("max_residual")?.powi(2),
        curve: false,
    };
    let basis = lcm::basis(s, ("quest", &i), (g.frames, lcm::stride("quest", p)?))?;
    let solve = |job: &Lcm, y: &S::Vector| {
        let built = (basis.as_deref())
            .map(|b| table::build("quest", job, b))
            .transpose()?;
        let table = s.table(job.table_len(), built.as_deref())?;
        let mut planes = s.vector(job.planes() * g.plane())?;
        s.lcm(job, &table, y, &mut planes)?;
        Ok::<_, Error>(planes)
    };
    if !subtract {
        let planes = solve(&job, y)?;
        s.unstack(g.plane(), &planes, out)?;
        return lcm::record(s, g, (out, 5), rec);
    }
    // The first pass tells the metabolites from the background; its residual is not judged.
    let first = Lcm {
        curve: true,
        limit: f64::INFINITY,
        ..job
    };
    let planes = solve(&first, y)?;
    let map = || s.vector(g.plane());
    let maps = s.vector((6 * first.k + 2) * g.plane())?;
    let mut parts = [maps, map()?, map()?, map()?, s.vector(g.n())?];
    s.unstack(g.plane(), &planes, &mut parts)?;
    let [_, valid, reason, iterations, left] = &mut parts;
    s.axpby(num(1.0), y, num(-1.0), left)?;
    background::model(s, &background(p)?, (g.frames, g.plane()), left)?;
    let mut clean = s.vector(g.n())?;
    s.copy(y, &mut clean)?;
    s.axpby(num(-1.0), left, num(1.0), &mut clean)?;
    let planes = solve(&Lcm { skip: 0, ..job }, &clean)?;
    s.copy(left, &mut out[9])?;
    s.unstack(g.plane(), &planes, &mut out[..9])?;
    // Without a first fit the second finds no signal (1): the reason is the first one's, and the
    // steps are those of both.
    s.axpby(num(1.0), reason, num(1.0), &mut out[7])?;
    s.axpby(num(1.0), valid, num(1.0), &mut out[7])?;
    s.fill(1.0, valid)?;
    s.axpby(num(-1.0), valid, num(1.0), &mut out[7])?;
    s.axpby(num(1.0), iterations, num(1.0), &mut out[8])?;
    lcm::record(s, g, (out, 5), rec)
}
