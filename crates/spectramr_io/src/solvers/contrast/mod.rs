//! Lane: maps from contrast preparation (arterial spin labelling, magnetisation transfer, CEST,
//! proton resonance frequency thermometry). Closed forms run as one [`Ops::formula`] per backend;
//! the fitted rows are models of the Levenberg-Marquardt engine in [`super::fit`].

use super::fit::Ops as FitOps;
use crate::core::error::Result;
use crate::solvers::methods::Record;
use crate::solvers::space::Grid;

mod cpu;

/// What this lane needs from a backend beyond the fits.
pub trait Ops: FitOps {
    /// [`Formula`] of `y`, `(items, E, C, h, w)`, over the float64 table and the voxels' `aux`,
    /// `(1 or items, h, w)`.
    fn formula(
        &self,
        job: &Formula,
        table: &Self::Table,
        aux: Option<&Self::Weights>,
        y: &Self::Vector,
        planes: &mut Self::Vector,
    ) -> Result<()>;
}

/// The closed forms of [`Formula`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum Rule {
    /// `scale sum_e a_e y_e / den` of the real parts; `den = aux` or `sum_e b_e y_e`. Table:
    /// `a[E], b[E]`. Planes: value, valid.
    Ratio = 0,
    /// Helms 2008 of the magnitudes PD, T1 and MT weighted. Table: flip angles (rad) and TR (s)
    /// of the three; `aux` scales the angles. Planes: mtsat (%), r1 (1/s), a, valid.
    MtSat = 1,
    /// `scale sum_{j <= e} angle(sum_c y_j conj y_{j-1})`. Table: `scale`. Planes: E values, valid.
    Prf = 2,
    /// `Z(-d0 + s) - Z(d0 + s)` of a Z-spectrum, `Z = S / S0` interpolated linearly, `s` the
    /// shift in `aux`. Table: `n0, n, i0[n0], i[n], offsets[n] (ascending), d0`. Planes:
    /// asymmetry, Z(d0), Z(-d0), valid.
    Asym = 3,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Formula {
    pub rule: Rule,
    pub e: usize,
    pub coils: usize,
    pub h_w: usize,
    pub scale: f64,
    /// The denominator of a [`Rule::Ratio`] is the voxel's `aux`.
    pub per_voxel: bool,
    /// A [`Rule::Ratio`] reads magnitudes, else real parts.
    pub magnitude: bool,
    /// Length of the table.
    pub len: usize,
}

impl Formula {
    pub fn planes(&self) -> usize {
        match self.rule {
            Rule::Ratio => 2,
            Rule::MtSat | Rule::Asym => 4,
            Rule::Prf => self.e + 1,
        }
    }
}

/// Solves `job` of `y` and hands its planes to the outputs.
fn solve<S: crate::solvers::Backend>(
    s: &S,
    job: &Formula,
    table: &S::Table,
    aux: Option<&S::Weights>,
    y: &S::Vector,
    (g, out): (Grid, &mut [S::Vector]),
    rec: &Record<S>,
) -> Result<()> {
    let mut planes = s.vector(job.planes() * g.plane())?;
    s.formula(job, table, aux, y, &mut planes)?;
    s.unstack(g.plane(), &planes, out)?;
    rec.done(s)
}

mod asl_buxton;
mod asl_cbf;
mod cest_asym;
mod cest_lorentzian;
mod mtr;
mod mtsat;
mod prf_temperature;
mod wassr;

super::methods::methods! {
    asl_cbf,
    asl_buxton,
    mtr,
    mtsat,
    cest_asym,
    wassr,
    cest_lorentzian,
    prf_temperature,
}
