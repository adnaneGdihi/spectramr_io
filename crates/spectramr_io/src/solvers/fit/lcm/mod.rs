//! The linear-combination fit of a free induction decay: a set of basis signals, each with its own
//! amplitude, small frequency shift and extra Lorentzian broadening, under one phase. In the time
//! domain ([`super::quest`]) every sample is a row; in the frequency domain
//! ([`super::spectrum_basis_fit`]) the rows are the real part of the phased spectrum in a window,
//! and a regularised cubic spline is the baseline. One engine, [`Mixtures::lcm`], serves both.

use super::*;
use crate::solvers::lowrank::dense::Dense;
use crate::solvers::params::Params;
use crate::solvers::space::{C32, Grid};
use crate::solvers::space_cpu::{CpuSpace, CpuVector};

pub(super) mod background;
mod model;
mod normal;
pub(super) mod table;
#[cfg(test)]
mod tests;
mod voxel;

/// The most basis signals and splines of an [`Lcm`].
pub const MAX_BASIS: usize = 32;
pub const MAX_SPLINES: usize = 64;
/// Broadenings tried at the start, as shares of the widest.
pub const STARTS: [f64; 3] = [0.05, 0.2, 0.5];
/// The step between the shifts tried at the start, Hz.
pub const SHIFT_STEP: f64 = 2.5;
const MAX_SHIFTS: usize = 1025;
/// A signal of at least this share of the strongest (at unit energy) must be inside its bounds.
const PRESENT: f64 = 0.25;

/// The rows of a frequency-domain fit: bins `first .. first + rows` of an `m`-point DFT, `m` the
/// power of two from `2 n`, so that the real part keeps the whole signal of `n` causal samples.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Window {
    pub m: usize,
    pub first: i64,
    pub rows: usize,
    /// Cubic B-splines of the baseline.
    pub splines: usize,
    /// Weight of the squared second differences of their coefficients.
    pub smooth: f64,
    /// ppm per bin.
    pub ppm: f64,
}

/// The unknowns are, in this order, the amplitudes, shifts (Hz) and broadenings (Hz) of the `k`
/// signals, the phase (rad), its slope (rad/ppm) and the spline coefficients. With `n_eff` rows and
/// `E = |r|^2 + smooth |D2 beta|^2` it minimises
/// `n_eff ln E + sum_m (s_m - mean s)^2 / sd_s^2 + (d_m - mean d)^2 / sd_d^2 + slope^2 / sd_p^2`,
/// the least-squares fit with the noise variance estimated along with the rest.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Lcm {
    pub n: usize,
    /// First samples left out (time domain).
    pub skip: usize,
    pub k: usize,
    pub window: Option<Window>,
    pub h_w: usize,
    pub dt: f64,
    /// A shift lies within this of 0, Hz.
    pub reach: f64,
    /// A broadening lies in `0 ..= widest`, Hz.
    pub widest: f64,
    /// Prior deviations of shift, broadening and phase slope; 0 is no prior, and no slope.
    pub sd: [f64; 3],
    pub max_iter: u32,
    pub gtol: f64,
    pub xtol: f64,
    /// Valid only if `||r||^2 <= limit ||z||^2`.
    pub limit: f64,
    /// Return the curve: the fitted signal in time, or the baseline over the spectrum.
    pub curve: bool,
}

/// Reals are padded to pairs: the device reads complex values from 16-byte addresses.
pub fn even(n: usize) -> usize {
    n.next_multiple_of(2)
}

impl Lcm {
    pub fn splines(&self) -> usize {
        self.window.map_or(0, |w| w.splines)
    }

    /// Complex rows.
    pub fn rows(&self) -> usize {
        self.window.map_or(self.n - self.skip, |w| w.rows)
    }

    /// Independent reals among the rows.
    pub fn effective(&self) -> f64 {
        match self.window {
            Some(w) => 2.0 * (self.n * w.rows) as f64 / w.m as f64,
            None => 2.0 * self.rows() as f64,
        }
    }

    /// Unknowns; without a window the slope is held at 0.
    pub fn unknowns(&self) -> usize {
        3 * self.k + 2 + self.splines()
    }

    /// Columns of the start's linear fit.
    pub fn columns(&self) -> usize {
        self.k + self.splines()
    }

    /// Shifts tried at the start, centred on 0.
    pub fn shifts(&self) -> usize {
        (2 * (self.reach / SHIFT_STEP).floor() as usize + 1).min(MAX_SHIFTS)
    }

    pub fn shift(&self, i: usize) -> f64 {
        let half = (self.shifts() / 2) as f64;
        (i as f64 - half) * SHIFT_STEP.max(self.reach / (half + 1.0))
    }

    /// Amplitude, shift and broadening per signal, `crlb (k, 3)`, the phase (and its slope with a
    /// window), `residual, valid, reason, iterations`, and the curve.
    pub fn planes(&self) -> usize {
        let curve = if self.curve { self.n } else { 0 };
        6 * self.k + 5 + usize::from(self.window.is_some()) + curve
    }

    /// Norms `k`; the unit basis `(k, n)` complex; per row the first spline and four values; per
    /// start `V = L^-1 C^H (columns, rows)` and `L^-H`, complex, `L L^H = C^H C`; with a window the
    /// `m` roots of unity `exp(-2 pi i j / m)`, which only the device reads.
    pub fn table_len(&self) -> usize {
        let (c, r) = (self.columns(), self.rows());
        let splines = if self.splines() > 0 { even(5 * r) } else { 0 };
        let roots = self.window.map_or(0, |w| 2 * w.m);
        even(self.k) + 2 * self.k * self.n + splines + 2 * STARTS.len() * c * (r + c) + roots
    }
}

/// The parts of the table.
#[derive(Clone, Copy)]
pub struct LcmTable<'a> {
    pub norms: &'a [f64],
    pub basis: &'a [f64],
    pub splines: &'a [f64],
    pub starts: &'a [f64],
}

impl<'a> LcmTable<'a> {
    pub fn of(job: &Lcm, t: &'a [f64]) -> Self {
        let (norms, t) = t.split_at(even(job.k));
        let (basis, t) = t.split_at(2 * job.k * job.n);
        let splines = if job.splines() > 0 {
            even(5 * job.rows())
        } else {
            0
        };
        let (splines, starts) = t.split_at(splines);
        LcmTable {
            norms,
            basis,
            splines,
            starts,
        }
    }
}

/// What the basis fits need from a backend beyond [`Ops`].
pub trait Mixtures: Ops + Dense {
    /// [`Lcm`] of `y`, `(items, n, h, w)`, with the table of [`Lcm::table_len`].
    fn lcm(
        &self,
        job: &Lcm,
        table: &Self::Table,
        y: &Self::Vector,
        planes: &mut Self::Vector,
    ) -> Result<()>;
    /// `H^H H` of the Hankel matrix (`window` columns) of the first `points` samples of every
    /// voxel of `y`, `(items, n, h_w)`, into one matrix per voxel.
    fn hankel_grams(
        &self,
        y: &Self::Vector,
        shape: (usize, usize),
        points: usize,
        grams: &mut Self::Mat,
    ) -> Result<()>;
}

impl Mixtures for CpuSpace<'_> {
    fn lcm(
        &self,
        job: &Lcm,
        table: &Vec<f64>,
        y: &CpuVector,
        planes: &mut CpuVector,
    ) -> Result<()> {
        voxel::run(self, job, table, y.get(), planes.get_mut()?)
    }

    fn hankel_grams(
        &self,
        y: &CpuVector,
        shape: (usize, usize),
        points: usize,
        grams: &mut Self::Mat,
    ) -> Result<()> {
        background::host_grams(self, y.get(), shape, points, grams)
    }
}

/// The basis of a call on the host: `(k, n)` at the dwell time of the data.
pub(super) fn basis<S: Mixtures>(
    s: &S,
    (method, i): (&str, &Inputs<S>),
    (n, stride): (usize, usize),
) -> Result<Option<Vec<C32>>> {
    let (v, dims) = i
        .complex("basis")
        .ok_or_else(|| Error::Value(format!("{method}: requires the array basis")))?;
    let held = dims[1];
    let Some(v) = s.fetch_vector(v)? else {
        return Ok(None);
    };
    if v.iter().any(|z| !z.is_finite()) {
        return Err(Error::Value(format!(
            "{method}: the array basis holds a NaN or an infinity"
        )));
    }
    Ok(Some(
        v.chunks(held)
            .flat_map(|row| row.iter().copied().step_by(stride).take(n))
            .collect(),
    ))
}

/// Every how many samples of the basis one of the data lies.
pub(super) fn stride(method: &str, p: &Params) -> Result<usize> {
    let dt = p.number("dt")?;
    let ratio = p.maybe("basis_dt")?.map_or(1.0, |b| dt / b);
    if ratio < 0.5 || (ratio - ratio.round()).abs() > 1e-4 {
        return Err(Error::Value(format!(
            "{method}: the dwell time dt = {dt} s must be a whole multiple of basis_dt; it is \
             {ratio} times that: resample the basis"
        )));
    }
    Ok(ratio.round() as usize)
}

/// Refuses a shape the engine does not take.
pub(super) fn shaped(method: &str, s: &super::super::check::Shape, p: &Params) -> Result<()> {
    lm::stopping(method, p)?;
    let n = s.coils.grid.frames;
    let basis = s.array("basis").unwrap_or(&[0, 0]);
    let (k, held) = (basis[0], basis[1]);
    let needed = (n - 1).saturating_mul(stride(method, p)?).saturating_add(1);
    if s.coils.coils != 1 || !(1..=MAX_BASIS).contains(&k) || n > MAX_FID || held < needed {
        return Err(Error::Value(format!(
            "{method}: needs a complex series (..., N, H, W) with N <= {MAX_FID} and basis (K, Nb) \
             with K <= {MAX_BASIS} and at least {needed} samples; got N = {n} and basis {basis:?}"
        )));
    }
    let reach = p.number("shift_max")?;
    if reach * p.number("dt")? > 0.25 {
        return Err(Error::Value(format!(
            "{method}: shift_max = {reach} Hz is over a quarter of the bandwidth"
        )));
    }
    Ok(())
}

/// The item's record from the outputs `residual .. iterations`, which start at `at`.
pub(super) fn record<S: Mixtures>(
    s: &S,
    grid: Grid,
    (out, at): (&[S::Vector], usize),
    rec: &Record<S>,
) -> Result<()> {
    let ran = (&out[at + 1], &out[at + 2], &out[at + 3]);
    lm::status(s, (grid.h, grid.w), ran, rec)
}

pub(super) const fn per_signal(name: &'static str, unit: &'static str) -> OutputSpec {
    OutputSpec {
        name,
        real: true,
        unit,
        dims: &[Dim::Of("basis", 0), Dim::Plane],
    }
}

pub(super) const CRLB: OutputSpec = OutputSpec {
    name: "crlb",
    real: true,
    unit: "arbitrary",
    dims: &[Dim::Of("basis", 0), Dim::Fixed(3), Dim::Plane],
};

pub(super) const BASIS: ArraySpec = ArraySpec::complex(
    "basis",
    2,
    "(K, Nb): the free induction decay of each metabolite at unit amount, t = n basis_dt from the \
     first sample of the data, with the data's sign (exp(+i 2 pi f t)) and zero frequency. Its \
     lines must be narrower than those of the data. A basis kept as spectra goes through the \
     inverse DFT first.",
);

pub(super) const SHARED: [ParamSpec; 4] = [
    number("dt", Default::Required, Must::Above(0.0), "Dwell time, s."),
    ParamSpec {
        name: "basis_dt",
        ty: Ty::Maybe(&Ty::Number),
        default: Default::None,
        must: Must::Above(0.0),
        doc: "Dwell time of the basis, s, of which dt is a whole multiple; None: dt.",
    },
    number(
        "shift_max",
        Default::Number(10.0),
        Must::Above(0.0),
        "A metabolite's frequency lies within this of its basis signal's, Hz.",
    ),
    number(
        "broadening_max",
        Default::Number(20.0),
        Must::Above(0.0),
        "The Lorentzian width added to a basis signal lies in 0 ..= broadening_max, Hz.",
    ),
];

pub(super) const fn prior(name: &'static str, default: f64, doc: &'static str) -> ParamSpec {
    number(name, Default::Number(default), Must::AtLeast(0.0), doc)
}
