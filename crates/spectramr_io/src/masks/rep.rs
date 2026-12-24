//! The repetition mask pair `(M1, M2)` of `complementary_rep_masking`: the 1-D line pair
//! (`complementary_rep_masking.py::draw_rep_masks`) and the 2-D trajectory pair
//! (`rep_mask_patterns.py::draw_rep_masks_2d`, radial and spiral; its Poisson-disc `M1` is the
//! `poisson` draw and enters [`m2_2d`] as given).
//!
//! Equivalence: bitwise given the owner's permutations and the trajectory's bins; the trajectory
//! coordinates carry `traj.rs`'s caveat, and the rotation by the drawn offset is a float32 2x2
//! product that torch runs through BLAS.

use super::super::core::error::{Error, Result};
use super::super::core::names::{List, Names};
use super::lattice::{self, LineFault};
use super::rank::Ladder;
use super::rules::{AcsRule, acs_lines, acs_window, py_round};
use super::traj::{Trajectory, bin_indices, rotated};
use std::ops::Range;

/// The second repetition's mask, by `mode` (`VALID_MODES`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mode {
    Independent,
    Same,
    FullTarget,
    Complementary,
}

impl Mode {
    /// The owner's mode names, sorted as its error lists them.
    pub const NAMES: [&'static str; 4] = ["complementary", "full_target", "independent", "same"];
    const ALL: [Mode; 4] = [
        Mode::Complementary,
        Mode::FullTarget,
        Mode::Independent,
        Mode::Same,
    ];

    const TABLE: Names<Mode> = Names::parallel(
        &Self::NAMES,
        &Self::ALL,
        "unknown mode {name:?}; one of {legal}",
        List::Plain,
    );

    pub fn parse(name: &str) -> Result<Self> {
        Ok(Self::TABLE.parse(name)?)
    }
}

/// The number of set entries of a 0/1 mask.
pub fn on(m: &[u8]) -> usize {
    m.iter().filter(|&&v| v != 0).count()
}

/// `_draw`: the ACS lines of `support` plus `candidates[perm[..extra]]`, `extra =
/// round(|support| / R) - |acs|`; raises when the ACS alone fills the budget.
fn draw_1d(support: &[u8], acs: &[u8], r: f64, perm: &[i64]) -> Result<Vec<u8>> {
    let cand: Vec<usize> = (0..support.len())
        .filter(|&i| support[i] != 0 && acs[i] == 0)
        .collect();
    let extra = py_round(on(support) as f64 / r) - on(acs) as i64;
    if extra <= 0 {
        return Err(Error::Value(format!(
            "the {} ACS lines fill the {}-line budget of R={r} on {} supported lines",
            on(acs),
            on(acs) as i64 + extra,
            on(support)
        )));
    }
    let mut mask = acs.to_vec();
    pick(&mut mask, &cand, perm, extra as usize)?;
    Ok(mask)
}

/// Hands `f` each `cand[perm[i]]` for `i < k`; `perm` must permute `cand`.
pub(super) fn for_chosen<T: Copy>(
    cand: &[T],
    perm: &[i64],
    k: usize,
    mut f: impl FnMut(T),
) -> Result<()> {
    if perm.len() != cand.len() {
        return Err(Error::Value(format!(
            "permutation of {} for {} candidates",
            perm.len(),
            cand.len()
        )));
    }
    for &p in &perm[..k.min(perm.len())] {
        let c = usize::try_from(p)
            .ok()
            .and_then(|p| cand.get(p))
            .ok_or_else(|| Error::Index(format!("index {p} out of range for {}", cand.len())))?;
        f(*c);
    }
    Ok(())
}

/// `mask[cand[perm[..k]]] = 1`.
pub(super) fn pick(mask: &mut [u8], cand: &[usize], perm: &[i64], k: usize) -> Result<()> {
    for_chosen(cand, perm, k, |c| mask[c] = 1)
}

/// `draw_rep_masks`: `(M1, M2 | ~support)` over `(W,)` lines. `perm1` permutes the candidate
/// lines of `M1`; `perm2` those of `M2` (`independent`) or the lines `M1` lacks (`complementary`).
pub fn pair_1d(
    support: &[u8],
    center_fraction: f64,
    r: f64,
    mode: Mode,
    perm1: &[i64],
    perm2: &[i64],
) -> Result<(Vec<u8>, Vec<u8>)> {
    let n = support.len();
    let mut acs = vec![0u8; n];
    for i in acs_lines(n, center_fraction, AcsRule::RoundOnDc { min: 0 }) {
        acs[i] = support[i];
    }
    let m1 = draw_1d(support, &acs, r, perm1)?;
    let m2 = match mode {
        Mode::Independent => draw_1d(support, &acs, r, perm2)?,
        _ => second(mode, support, &acs, &m1, r, perm2)?,
    };
    Ok((m1, or_unsupported(&m2, support)))
}

/// `M2` of the modes that follow from `M1`.
fn second(
    mode: Mode,
    support: &[u8],
    acs: &[u8],
    m1: &[u8],
    r: f64,
    perm: &[i64],
) -> Result<Vec<u8>> {
    match mode {
        Mode::Same => Ok(m1.to_vec()),
        Mode::FullTarget => Ok(support.to_vec()),
        Mode::Complementary => complement(support, acs, m1, r, perm),
        Mode::Independent => Err(no_second_draw("equispaced")),
    }
}

fn or_unsupported(m: &[u8], support: &[u8]) -> Vec<u8> {
    m.iter()
        .zip(support)
        .map(|(&m, &s)| m | u8::from(s == 0))
        .collect()
}

/// The refusal of a second mask by a `pattern` that draws nothing.
pub fn no_second_draw(pattern: &str) -> Error {
    Error::Value(format!(
        "complementary_rep_masking: pattern '{pattern}' draws no lines, so mode 'independent' has \
         no second draw. Use same, complementary or full_target."
    ))
}

/// The slice's acquired lines, which must be one run that holds `band` and one of `lines`.
pub fn acquired_lines(support: &[u8], band: &Range<usize>, lines: &[u8]) -> Result<Range<usize>> {
    let acquired: Vec<bool> = support.iter().map(|&s| s != 0).collect();
    lattice::acquired_window(&acquired, band, lines).map_err(line_fault)
}

pub fn line_fault(f: LineFault) -> Error {
    Error::Value(format!("complementary_rep_masking: {}.", f.text()))
}

/// `M1` of the `equispaced` pattern on `support`: every `R`-th acquired line and the whole band.
pub fn lattice_1d(support: &[u8], center_fraction: f64, r: f64) -> Result<Vec<u8>> {
    let band = acs_lines(
        support.len(),
        center_fraction,
        AcsRule::RoundOnDc { min: 0 },
    );
    let mut m1 = lattice::lines(support.len(), band.clone(), r)?;
    let window = acquired_lines(support, &band, &m1)?;
    for (l, v) in m1.iter_mut().enumerate() {
        *v *= u8::from(window.contains(&l));
    }
    Ok(m1)
}

/// `(M1, M2 | ~support)` of the `equispaced` pattern; `perm` as `perm2` of [`pair_1d`].
pub fn pair_lattice(
    support: &[u8],
    center_fraction: f64,
    r: f64,
    mode: Mode,
    m1: Vec<u8>,
    perm: &[i64],
) -> Result<(Vec<u8>, Vec<u8>)> {
    let n = support.len();
    let mut acs = vec![0u8; n];
    acs[acs_lines(n, center_fraction, AcsRule::RoundOnDc { min: 0 })].fill(1);
    let m2 = second(mode, support, &acs, &m1, r, perm)?;
    Ok((m1, or_unsupported(&m2, support)))
}

/// `_m2_complementary` (1-D and 2-D alike): the calibration bins plus the supported bins `M1`
/// lacks, subsampled by `perm` to `|M1 \ calib|` above R = 2.
fn complement(support: &[u8], calib: &[u8], m1: &[u8], r: f64, perm: &[i64]) -> Result<Vec<u8>> {
    let rest: Vec<usize> = (0..support.len())
        .filter(|&i| support[i] != 0 && m1[i] == 0)
        .collect();
    let mut m2 = calib.to_vec();
    if r > 2.0 {
        let budget = (0..m1.len())
            .filter(|&i| m1[i] != 0 && calib[i] == 0)
            .count();
        pick(&mut m2, &rest, perm, budget)?;
    } else {
        rest.iter().for_each(|&i| m2[i] = 1);
    }
    Ok(m2)
}

/// The 2-D grid of `draw_rep_masks_2d`: `support` `(W,)` repeated over `h` rows, and the
/// calibration window inside it.
pub fn grid_2d(support: &[u8], h: usize, center_fraction: f64) -> (Vec<u8>, Vec<u8>) {
    let w = support.len();
    let grid: Vec<u8> = (0..h * w).map(|i| support[i % w]).collect();
    let mut calib = vec![0u8; h * w];
    let (rows, cols) = acs_window(h, w, center_fraction);
    for r in rows {
        for c in cols.clone() {
            calib[r * w + c] = grid[r * w + c];
        }
    }
    (grid, calib)
}

/// `_trajectory_drawer`'s `M1` for an ordering already rotated by the drawn offset: the ladder
/// prefix reaching `count` supported bins, or one quantum less when that lands nearer.
pub fn trajectory_m1(
    ordering: &Trajectory,
    quantum: usize,
    grid: &[u8],
    calib: &[u8],
    h: usize,
    count: usize,
) -> Result<Vec<u8>> {
    let w = grid.len() / h.max(1);
    let (rows, cols) = bin_indices(ordering, h, w);
    let core: Vec<u8> = calib
        .iter()
        .zip(grid)
        .map(|(&c, &g)| c | u8::from(g == 0))
        .collect();
    let ladder = Ladder::new(&rows, &cols, h, w, quantum, &core)?;
    let unsupported = grid.iter().filter(|&&g| g == 0).count();
    let reach = ladder.sample_count((count + unsupported) as f64 / (h * w) as f64)?;
    let mut best: Option<(usize, Vec<u8>)> = None;
    for s in [reach, reach.saturating_sub(quantum)] {
        let mut m = vec![0u8; h * w];
        ladder.mask_into(s, &mut m)?;
        m.iter_mut().zip(grid).for_each(|(v, &g)| *v &= g);
        let gap = on(&m).abs_diff(count);
        if best.as_ref().is_none_or(|(g, _)| gap < *g) {
            best = Some((gap, m));
        }
    }
    Ok(best.map(|(_, m)| m).unwrap_or_default())
}

/// `rotated(ordering, offset)` then [`trajectory_m1`].
pub fn trajectory_m1_at(
    ordering: &(Trajectory, usize),
    offset: f64,
    grid: &[u8],
    calib: &[u8],
    h: usize,
    count: usize,
) -> Result<Vec<u8>> {
    trajectory_m1(
        &rotated(&ordering.0, offset),
        ordering.1,
        grid,
        calib,
        h,
        count,
    )
}

/// `draw_rep_masks_2d`'s budget `round(|grid| / R)`, refused when the calibration fills it.
pub fn count_2d(grid: &[u8], calib: &[u8], r: f64) -> Result<usize> {
    let count = py_round(on(grid) as f64 / r).max(0) as usize;
    if on(calib) >= count {
        return Err(Error::Value(format!(
            "the {}-bin calibration region fills the {count}-bin budget of R={r} on {} bins",
            on(calib),
            on(grid)
        )));
    }
    Ok(count)
}

/// `M2 | ~grid` of the 2-D pair from `M1`; `independent` takes the second draw `m1_again`,
/// `complementary` the permutation `perm` of the supported bins `M1` lacks.
pub fn m2_2d(
    mode: Mode,
    grid: &[u8],
    calib: &[u8],
    m1: &[u8],
    r: f64,
    m1_again: Option<&[u8]>,
    perm: &[i64],
) -> Result<Vec<u8>> {
    let m2 = match mode {
        Mode::Independent => m1_again
            .ok_or_else(|| Error::Value("independent mode needs the second draw".into()))?
            .to_vec(),
        Mode::Same => m1.to_vec(),
        Mode::FullTarget => grid.to_vec(),
        Mode::Complementary => complement(grid, calib, m1, r, perm)?,
    };
    Ok(m2
        .iter()
        .zip(grid)
        .map(|(&m, &g)| m | u8::from(g == 0))
        .collect())
}
