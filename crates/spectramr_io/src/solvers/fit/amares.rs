//! `amares`: damped oscillators fitted to a free induction decay under prior knowledge.

use super::*;
use crate::sample::args::Ty;
use crate::solvers::check::Shape;
use crate::solvers::params::{Default, Must, ParamSpec, Params};
use Dim::{Fixed, Of, Plane};

const fn lines(name: &'static str, unit: &'static str) -> OutputSpec {
    OutputSpec {
        name,
        real: true,
        unit,
        dims: &[Of("initial", 0), Plane],
    }
}

pub static META: SolverMeta = SolverMeta {
    name: "amares",
    needs_phase: PhaseNeed::Complex,
    doc: "A free induction decay as a sum of a exp(i (2 pi f t + phi)) exp(-pi dnu t), t = n dt, \
          per voxel by Levenberg-Marquardt from the initial frequencies and linewidths, amplitudes \
          and phases started by linear least squares. Prior knowledge: per parameter a window \
          and ties p[r] = ratio p[source] + delta. crlb is the Cramer-Rao standard deviation \
          (K, 4): amplitude (input units), frequency (Hz), linewidth (Hz), phase (rad).",
    citation: "Vanhamme, van den Boogaart & Van Huffel, J Magn Reson 129:35 (1997)",
    workflows: &[Workflow::Spectroscopic],
    signal_model: Some("mrs_lorentzian"),
    coupled: &["spectral"],
    arrays: &[
        ArraySpec::real(
            "initial",
            2,
            "(K, 2): frequency and linewidth of each resonance to start from, Hz.",
        ),
        ArraySpec::real(
            "ties",
            3,
            "(K, 4, 3): for amplitude, frequency, linewidth, phase of each resonance the source \
             resonance (-1 free), ratio and delta. A source is itself free.",
        )
        .optional(),
    ],
    outputs: &[
        lines("amplitudes", "as_input"),
        lines("frequencies_hz", "Hz"),
        lines("linewidths_hz", "Hz"),
        lines("phases_rad", "rad"),
        OutputSpec {
            name: "crlb",
            real: true,
            unit: "arbitrary",
            dims: &[Of("initial", 0), Fixed(4), Plane],
        },
        RESIDUAL,
        VALID,
        lm::REASON,
        lm::ITERATIONS,
    ],
    params: &[
        &[
            number("dt", Default::Required, Must::Above(0.0), "Dwell time, s."),
            ParamSpec {
                name: "n_skip",
                ty: Ty::Int,
                default: Default::Int(0),
                must: Must::AtLeast(0.0),
                doc: "First samples left out of the fit.",
            },
            number(
                "f_window",
                Default::Number(20.0),
                Must::Above(0.0),
                "A frequency stays within this of its initial value, Hz.",
            ),
            number(
                "linewidth_max",
                Default::Number(100.0),
                Must::Above(0.0),
                "Linewidths lie in (0, linewidth_max), Hz.",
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
    lm::stopping("amares", p)?;
    let e = s.coils.grid.frames;
    let initial = s.array("initial");
    let k = initial.map_or(0, |d| d[0]);
    let shaped =
        initial.is_some_and(|d| d[1] == 2) && s.array("ties").is_none_or(|d| d == [k, 4, 3]);
    let skip = p.count("n_skip")?;
    if !shaped || s.coils.coils != 1 || k == 0 || k > MAX_LINES || e > MAX_FID || e < skip + 4 * k {
        return Err(Error::Value(format!(
            "amares: needs a complex series (..., N, H, W), initial (K, 2) with K <= {MAX_LINES}, \
             ties (K, 4, 3) and n_skip + 4 K <= N <= {MAX_FID}; got N = {e}, initial {initial:?}"
        )));
    }
    Ok(())
}

/// The table of [`Amares`] and the number of free parameters.
fn knowledge(
    initial: &[f64],
    ties: Option<&[f64]>,
    (window, widest): (f64, f64),
) -> Result<(Vec<f64>, usize)> {
    let k = initial.len() / 2;
    // Non-finite entries are refused with the other arrays, before this runs.
    let bad = |r: &[f64]| !(r[1] >= 0.0 && r[1] <= widest);
    if let Some(r) = initial.as_chunks::<2>().0.iter().position(|c| bad(c)) {
        return Err(Error::Value(format!(
            "amares: initial of resonance {r} needs a linewidth in 0..=linewidth_max = {widest}; \
             got (frequency, linewidth) = {:?}",
            &initial[2 * r..2 * r + 2]
        )));
    }
    let free = [-1.0, 1.0, 0.0];
    let tie = |r: usize, j: usize| {
        ties.map_or(free, |t| {
            let at = 3 * (4 * r + j);
            [t[at], t[at + 1], t[at + 2]]
        })
    };
    let mut slot = vec![usize::MAX; 4 * k];
    let (mut lo, mut hi, mut start) = (Vec::new(), Vec::new(), Vec::new());
    for r in 0..k {
        for j in 0..4 {
            if tie(r, j)[0] >= 0.0 {
                continue;
            }
            slot[4 * r + j] = start.len();
            let (f, width) = (initial[2 * r], initial[2 * r + 1]);
            let (low, high, at) = match j {
                1 => (f - window, f + window, f),
                2 => (0.0, widest, width),
                _ => (f64::NEG_INFINITY, f64::INFINITY, 0.0),
            };
            lo.push(low);
            hi.push(high);
            start.push(at);
        }
    }
    let mut table = Vec::with_capacity(12 * k + 3 * 4 * MAX_LINES);
    for r in 0..k {
        for j in 0..4 {
            let [source, ratio, delta] = tie(r, j);
            let entry = if source == -1.0 {
                [slot[4 * r + j] as f64, 1.0, 0.0]
            } else {
                let s = source as usize;
                if source.fract() != 0.0 || source < 0.0 || s >= k || slot[4 * s + j] == usize::MAX
                {
                    return Err(Error::Value(format!(
                        "amares: the tie of resonance {r}, quantity {j} names {source}, which is \
                         not a free resonance (-1 leaves it free)"
                    )));
                }
                if !(ratio != 0.0 && ratio.is_finite() && delta.is_finite()) {
                    return Err(Error::Value(format!(
                        "amares: the tie of resonance {r}, quantity {j} needs a non-zero ratio \
                         and a finite delta"
                    )));
                }
                [slot[4 * s + j] as f64, ratio, delta]
            };
            table.extend(entry);
        }
    }
    let q = start.len();
    for mut v in [lo, hi, start] {
        v.resize(4 * MAX_LINES, 0.0);
        table.extend(v);
    }
    Ok((table, q))
}

pub fn run<S: crate::solvers::Backend>(
    s: &S,
    i: Inputs<S>,
    p: &Params,
    out: &mut [S::Vector],
    rec: &Record<S>,
) -> Result<()> {
    let g = i.coils.grid;
    let (max_iter, gtol, xtol) = lm::stopping("amares", p)?;
    let (initial, dims) = i
        .real("initial")
        .ok_or_else(|| Error::Value("amares: requires the array initial".into()))?;
    let k = dims[0];
    let ties = match i.real("ties") {
        Some(t) => s.host(t.0)?,
        None => None,
    };
    let window = (p.number("f_window")?, p.number("linewidth_max")?);
    let built = match s.host(initial)? {
        Some(v) => Some(knowledge(&v, ties.as_deref(), window)?),
        None => None,
    };
    let mut job = Amares {
        e: g.frames,
        skip: p.count("n_skip")?,
        k,
        q: 4 * k,
        h_w: g.plane(),
        dt: p.number("dt")?,
        max_iter,
        gtol,
        xtol,
        limit: p.number("max_residual")?.powi(2),
    };
    if let Some((_, q)) = &built {
        job.q = *q;
    }
    let table = s.table(job.table_len(), built.as_ref().map(|b| b.0.as_slice()))?;
    let mut planes = s.vector(job.planes() * g.plane())?;
    s.amares(&job, &table, i.y.kspace()?, &mut planes)?;
    s.unstack(g.plane(), &planes, out)?;
    lm::status(s, (g.h, g.w), (&out[6], &out[7], &out[8]), rec)
}
