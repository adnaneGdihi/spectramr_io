//! The accelerator families that rank whole lines, and `density_nested` (lines or bins), on one
//! `(h, w)` plane. `rows = true` is the owners' `line_axis="y"` (a line is a row, dim -2);
//! `false` is `"x"` (a column, dim -1). Rankings are the owner's draws, as in `points.rs`.

use super::super::core::error::{Error, Result};
use super::super::core::names::{List, Names};
use super::rank::{ensure_budget, scatter_lines, scatter_points, stable_by_key};
use super::rep::for_chosen;
use super::rules::{AcsRule, acs_lines, center_patch, lines_of, plane, py_round, radius_grid};
use std::ops::Range;

/// `UniformCartesianKSpaceAccelerator`: the centred band of `center_fraction` (the caller's
/// current, possibly shrunk, value), then lines of `perm` (a permutation of the lines outside
/// the band, ascending), then the line budget with `budget_perm` (a permutation of all lines).
#[allow(clippy::too_many_arguments)]
pub fn uniform_cartesian(
    h: usize,
    w: usize,
    rows: bool,
    center_fraction: f64,
    fraction: f64,
    perm: &[i64],
    budget_perm: &[i64],
    out: &mut [u8],
) -> Result<()> {
    plane(out, h, w)?;
    let (n, _) = lines_of(h, w, rows);
    let band = acs_lines(n, center_fraction, AcsRule::RoundFromEdge { min: 1 });
    for l in band.clone() {
        scatter_lines(out, h, w, rows, &[l as i64], 1)?;
    }
    let effective = fraction.max(center_fraction);
    let remaining = py_round(n as f64 * effective).max(1) - band.len() as i64;
    let pool: Vec<i64> = (0..n as i64)
        .filter(|l| !band.contains(&(*l as usize)))
        .collect();
    if remaining > 0 && !pool.is_empty() {
        let mut chosen = Vec::new();
        for_chosen(&pool, perm, remaining as usize, |l| chosen.push(l))?;
        scatter_lines(out, h, w, rows, &chosen, chosen.len())?;
    }
    let desired = py_round((h * w) as f64 * effective).max(1);
    ensure_budget(out, h, w, desired, Some(rows), budget_perm)
}

/// `VDCartesian1DAccelerator`: one line ranking, the nominal band of `center_fraction`
/// centre-out (by distance to line `n // 2`), then `perm` (the owner's multinomial order of the
/// density outside it), cut at `max(1, round(n e))` with `e = max(fraction, current)`; then the
/// line budget.
#[allow(clippy::too_many_arguments)]
pub fn vd_cartesian_1d(
    h: usize,
    w: usize,
    rows: bool,
    center_fraction: f64,
    current_center_fraction: f64,
    fraction: f64,
    perm: &[i64],
    budget_perm: &[i64],
    out: &mut [u8],
) -> Result<()> {
    plane(out, h, w)?;
    let (n, _) = lines_of(h, w, rows);
    let effective = fraction.max(current_center_fraction);
    let k = py_round(n as f64 * center_fraction).max(1);
    let start = (n as i64 - k).div_euclid(2);
    let dc = (n / 2) as f32;
    let band = stable_by_key((start..start + k).collect(), |l| (l as f32 - dc).abs());
    let ranking = [band, perm.to_vec()].concat();
    let lines = py_round(n as f64 * effective).max(1) as usize;
    scatter_lines(out, h, w, rows, &ranking, lines)?;
    let desired = py_round((h * w) as f64 * effective).max(1);
    ensure_budget(out, h, w, desired, Some(rows), budget_perm)
}

/// `partial_fourier`'s one precondition on its fraction.
pub fn check_pf_fraction(pf_fraction: f64) -> Result<()> {
    if !(0.5..=1.0).contains(&pf_fraction) {
        return Err(Error::Value(format!(
            "partial_fourier: pf_fraction must be between 0.5 and 1.0, got {pf_fraction}"
        )));
    }
    Ok(())
}

/// The k-space half `partial_fourier` keeps: line indices from DC (`n // 2`) up to `n - 1`.
pub const PARTIAL_FOURIER_SIDE: &str = "positive";

/// The half of k-space a partial-Fourier block keeps whole.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Side {
    /// From DC to the last line.
    Positive,
    /// From the first line to DC.
    Negative,
}

impl Side {
    pub const NAMES: Names<Side> = Names::pairs(
        &[
            (PARTIAL_FOURIER_SIDE, Side::Positive),
            ("negative", Side::Negative),
        ],
        "partial_fourier: unknown side {name:?}; one of {legal}",
        List::Plain,
    );
}

/// The one run of `max(round(|acquired| pf), the half through dc)` lines a partial-Fourier scan
/// takes of the `acquired` ones, from the edge of its `side`. `acquired` must hold `dc`.
pub fn partial_fourier_lines(
    acquired: Range<usize>,
    dc: usize,
    pf: f64,
    side: Side,
) -> Range<usize> {
    let k = py_round(acquired.len() as f64 * pf) as usize;
    match side {
        Side::Positive => acquired.end - k.max(acquired.end - dc)..acquired.end,
        Side::Negative => acquired.start..acquired.start + k.max(dc + 1 - acquired.start),
    }
}

/// `PartialFourierKSpaceAccelerator` ("Half Scan", a contiguous block resting on Hermitian
/// symmetry): the `k = max(round(n pf), n - n // 2)` lines `[n - k, n)`, i.e. the positive half
/// from its edge through DC plus an overlap of `k - (n - n // 2)` lines below DC (`k` rounds up to
/// keep DC for odd `n`), united with the centre patch of `center_fraction`, which may reach below
/// the block. The owner kept a block centred on DC, which is a low-pass, not partial Fourier.
/// Raises only for `pf_fraction` outside `[0.5, 1]`. The caller reads the realised fraction off
/// the mask (`mask_into` returns it). Deterministic.
pub fn partial_fourier(
    h: usize,
    w: usize,
    rows: bool,
    pf_fraction: f64,
    center_fraction: f64,
    out: &mut [u8],
) -> Result<()> {
    plane(out, h, w)?;
    check_pf_fraction(pf_fraction)?;
    let (n, _) = lines_of(h, w, rows);
    let lines: Vec<i64> = partial_fourier_lines(0..n, n / 2, pf_fraction, Side::Positive)
        .map(|l| l as i64)
        .collect();
    scatter_lines(out, h, w, rows, &lines, lines.len())?;
    center_patch(out, h, w, center_fraction).map(|_| ())
}

/// `DensityNestedKSpaceAccelerator`: a centre-out core of `core_fraction` (a disc of that area
/// for bins, a band of that width for lines), then `periphery` (the owner's Gumbel-top-k order
/// of the density outside it), cut at `max(1, round(units fraction))`.
pub fn density_nested(
    h: usize,
    w: usize,
    line_rows: Option<bool>,
    core_fraction: f64,
    fraction: f64,
    periphery: &[i64],
    out: &mut [u8],
) -> Result<()> {
    plane(out, h, w)?;
    let (radius, bound, units) = match line_rows {
        None => {
            let total = (h * w) as f64;
            let b = ((total * core_fraction).max(1.0) / std::f64::consts::PI).sqrt();
            (radius_grid(h, w), b, h * w)
        }
        Some(rows) => {
            let (n, _) = lines_of(h, w, rows);
            let dc = (n / 2) as f32;
            let r = (0..n).map(|l| (l as f32 - dc).abs()).collect();
            (r, (n as f64 * core_fraction).max(1.0) / 2.0, n)
        }
    };
    let bound = bound as f32;
    let core: Vec<i64> = (0..units as i64)
        .filter(|&i| radius[i as usize] <= bound)
        .collect();
    let core = stable_by_key(core, |i| radius[i as usize]);
    let rest = units - core.len();
    if periphery.len() < rest {
        return Err(Error::Value(format!(
            "periphery of {} for {rest} units outside the core",
            periphery.len()
        )));
    }
    let ranking = [core, periphery[..rest].to_vec()].concat();
    let k = py_round(units as f64 * fraction).max(1) as usize;
    match line_rows {
        None => scatter_points(out, &ranking, k),
        Some(rows) => scatter_lines(out, h, w, rows, &ranking, k),
    }
}
