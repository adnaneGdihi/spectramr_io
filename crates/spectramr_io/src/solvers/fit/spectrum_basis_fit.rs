//! `spectrum_basis_fit`: the frequency-domain fit of a metabolite basis set with a regularised spline
//! baseline.

use super::lcm::{
    self, BASIS, CRLB, Lcm, MAX_SPLINES, Mixtures, SHARED, Window, per_signal, prior, table,
};
use super::*;
use crate::solvers::check::Shape;
use crate::solvers::params::Params;
use Dim::{Coupled, Plane};

const NAME: &str = "spectrum_basis_fit";

pub static META: SolverMeta = SolverMeta {
    name: NAME,
    needs_phase: PhaseNeed::Complex,
    doc: "The real part of the phased spectrum in a ppm window as sum_m a_m M_m + B beta, M_m the \
          spectrum of b_m(t) exp((2 pi i s_m - pi d_m) t), B cubic B-splines whose second \
          differences are penalised, a_m >= 0, per voxel. Gaussian priors hold each metabolite's \
          shift and broadening near their mean over the metabolites. baseline is B beta over \
          the bins of fftshift(fft(y, norm=ortho)), 0 outside the window, to be compared with \
          Re(exp(-i (phase_rad + phase_slope (ppm - middle))) spectrum), middle the mean ppm of \
          the window's bins. crlb is the Cramer-Rao \
          standard deviation (K, 3): amount, shift (Hz), broadening (Hz), the priors and the \
          penalty counted as information.",
    citation: "Provencher, Magn Reson Med 30:672 (1993)",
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
        map("phase_slope", "rad/ppm"),
        RESIDUAL,
        VALID,
        lm::REASON,
        lm::ITERATIONS,
        OutputSpec {
            name: "baseline",
            real: true,
            unit: "as_input",
            dims: &[Coupled, Plane],
        },
    ],
    params: &[
        &SHARED,
        &[
            number(
                "f0_mhz",
                Default::Required,
                Must::Above(0.0),
                "Spectrometer frequency, MHz: Hz per ppm.",
            ),
            number(
                "ppm_centre",
                Default::Number(4.65),
                Must::Any,
                "ppm at zero frequency (4.65, water); ppm grows with the frequency.",
            ),
            number(
                "ppm_min",
                Default::Number(0.2),
                Must::Any,
                "Lower edge of the window.",
            ),
            number(
                "ppm_max",
                Default::Number(4.0),
                Must::Any,
                "Upper edge of the window.",
            ),
            number(
                "knot_spacing",
                Default::Number(0.15),
                Must::Above(0.0),
                "Largest distance between the baseline's knots, ppm.",
            ),
            number(
                "baseline_smoothness",
                Default::Number(0.1),
                Must::Above(0.0),
                "Weight of the squared second differences of the spline coefficients, each term \
                 relative to its own trace.",
            ),
            prior(
                "shift_sd",
                0.5,
                "Prior deviation of a metabolite's shift from the mean shift, Hz; 0: none.",
            ),
            prior(
                "broadening_sd",
                1.0,
                "Prior deviation of a metabolite's broadening from the mean, Hz; 0: none.",
            ),
            prior(
                "phase_slope_sd",
                0.0,
                "Prior deviation of the first-order phase, rad/ppm; 0 holds it at 0.",
            ),
            // A fit to the wrong lines, a frequency beyond shift_max, leaves 0.36 or more.
            max_residual(0.35, BELOW_RESIDUAL),
        ],
        // Large residuals and near-absent signals slow the descent: 50 leaves noisy voxels out.
        &lm::stop(200),
    ],
    convergence: Convergence::None,
    refuse,
    ..FIT
};

/// The bins and splines of the window for `n` samples.
fn window(n: usize, p: &Params) -> Result<Window> {
    let (low, high) = (p.number("ppm_min")?, p.number("ppm_max")?);
    let (dt, f0, centre) = (
        p.number("dt")?,
        p.number("f0_mhz")?,
        p.number("ppm_centre")?,
    );
    let m = (2 * n).next_power_of_two();
    let step = 1.0 / (m as f64 * dt);
    let bin = |ppm: f64| (ppm - centre) * f0 / step;
    let (first, last) = (bin(low).ceil() as i64, bin(high).floor() as i64);
    let half = m as i64 / 2;
    if !(low < high && first >= -half && last < half) {
        return Err(Error::Value(format!(
            "{NAME}: the window {low}..{high} ppm must be ascending and inside the bandwidth, \
             {:.3}..{:.3} ppm",
            centre - 0.5 / (dt * f0),
            centre + 0.5 / (dt * f0)
        )));
    }
    let intervals = ((high - low) / p.number("knot_spacing")?).ceil();
    let splines = intervals.clamp(1.0, 1e6) as usize + 3;
    let rows = (last - first + 1).max(0) as usize;
    if splines > MAX_SPLINES || 2 * rows * n < 2 * splines * m {
        return Err(Error::Value(format!(
            "{NAME}: {splines} baseline splines over {rows} bins; at most {MAX_SPLINES} and two \
             independent bins each are taken: change knot_spacing or the window"
        )));
    }
    // Both squared terms per unit of their trace.
    let filled: f64 = (0..rows)
        .map(|i| table::spline(splines, i as f64 / (rows - 1) as f64))
        .map(|s| s[1..].iter().map(|v| v * v).sum::<f64>())
        .sum();
    let rough = 6.0 * (splines - 2) as f64;
    Ok(Window {
        m,
        first,
        rows,
        splines,
        smooth: p.number("baseline_smoothness")? * filled / rough,
        ppm: step / f0,
    })
}

fn refuse(s: &Shape, p: &Params) -> Result<()> {
    lcm::shaped(NAME, s, p)?;
    let (n, k) = (s.coils.grid.frames, s.array("basis").map_or(0, |b| b[0]));
    let w = window(n, p)?;
    let free = 2 * w.rows * n / w.m;
    if free < 3 * k + w.splines + 2 {
        return Err(Error::Value(format!(
            "{NAME}: {free} independent bins are too few for {k} basis signals and {} splines",
            w.splines
        )));
    }
    Ok(())
}

pub fn run<S: Mixtures>(
    s: &S,
    i: Inputs<S>,
    p: &Params,
    out: &mut [S::Vector],
    rec: &Record<S>,
) -> Result<()> {
    let g = i.coils.grid;
    let (max_iter, gtol, xtol) = lm::stopping(NAME, p)?;
    let job = Lcm {
        n: g.frames,
        skip: 0,
        k: i.complex("basis").map_or(0, |b| b.1[0]),
        window: Some(window(g.frames, p)?),
        h_w: g.plane(),
        dt: p.number("dt")?,
        reach: p.number("shift_max")?,
        widest: p.number("broadening_max")?,
        sd: [
            p.number("shift_sd")?,
            p.number("broadening_sd")?,
            p.number("phase_slope_sd")?,
        ],
        max_iter,
        gtol,
        xtol,
        limit: p.number("max_residual")?.powi(2),
        curve: true,
    };
    let basis = lcm::basis(s, (NAME, &i), (g.frames, lcm::stride(NAME, p)?))?;
    let built = basis.map(|b| table::build(NAME, &job, &b)).transpose()?;
    let table = s.table(job.table_len(), built.as_deref())?;
    let mut planes = s.vector(job.planes() * g.plane())?;
    s.lcm(&job, &table, i.y.kspace()?, &mut planes)?;
    s.unstack(g.plane(), &planes, out)?;
    lcm::record(s, g, (out, 6), rec)
}
