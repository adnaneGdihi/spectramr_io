//! One slice's repetition masks for `ComplementaryRepMasking`: `draw_rep_masks` (lines) and
//! `draw_rep_masks_2d` (`poisson_disk`, `radial`/`golden_angle`, `spiral`) over `rep`, `traj`
//! and `poisson`, with the owner's refusals and messages.
//!
//! Draws: the owner's per slice (`Given`, parity), else Philox streams keyed by the seed salt,
//! `file_id`, the slice and `m1`/`m2` and never by the pass, so a scan keeps its masks across
//! epochs and `M1` is the same in every mode, as the owner's CRC32 generators. The Poisson radius
//! is bisected once per (allowed region, count) in a process-wide memo of 64, as `_RADIUS_CACHE`.
//! Peak memory: a few `(H, W)` byte planes.

use super::super::core::error::{Error, Result};
use super::super::core::lru::Lru;
use super::super::core::names::{List, Names};
use super::super::rng::{DrawId, Item, Stream};
use super::super::sample::pyrepr::general;
use super::lattice;
use super::poisson::{MaskProblem, bisect_radius, draw_batch_into};
use super::rep::{self, Mode, on};
use super::rep_partial::Partial;
use super::rules::{AcsRule, acs_lines, py_round};
use super::traj::{self, Trajectory};

const SLOPE: f64 = 3.0;
const R_TOLERANCE: f64 = 0.05;
const RADIUS_MEMO: usize = 64;

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Pattern {
    Lines,
    Poisson,
    Radial,
    Spiral,
    /// `masks::lattice`: every `R`-th acquired line plus the band.
    Equispaced,
    /// `masks::rep_partial`: one run of the acquired lines, longer on one side.
    Partial(Partial),
}

impl Pattern {
    /// The canonical name `resolve_pattern` returns (`golden_angle` draws as `radial`).
    pub fn parse(name: &str) -> Result<(Self, String)> {
        const NAMES: Names<Pattern> = Names::pairs(
            &[
                ("cartesian_1d", Pattern::Lines),
                ("poisson_disk", Pattern::Poisson),
                ("radial", Pattern::Radial),
                ("golden_angle", Pattern::Radial),
                ("spiral", Pattern::Spiral),
                (lattice::NAME, Pattern::Equispaced),
            ],
            "pattern {name:?}",
            List::Plain,
        );
        Ok((NAMES.parse(name)?, name.to_owned()))
    }

    /// Whether the pattern samples whole phase-encode lines rather than grid bins.
    pub fn is_lines(self) -> bool {
        matches!(
            self,
            Pattern::Lines | Pattern::Equispaced | Pattern::Partial(_)
        )
    }

    /// Refuses the options the pattern cannot serve.
    pub fn check(self, mode: Mode, r: f64) -> Result<()> {
        if let Pattern::Partial(_) = self {
            return Partial::check(mode, r);
        }
        if self != Pattern::Equispaced {
            return Ok(());
        }
        if mode == Mode::Independent {
            return Err(Error::Value(rep::NO_SECOND_LATTICE.into()));
        }
        lattice::check_step(r)
    }
}

/// The owner's draws for one slice: lines take `perm1`/`perm2`; a grid takes `M1` (`m1`), the
/// independent second draw (`again`) and the complement permutation (`perm2`).
#[derive(Clone, Debug, Default)]
pub struct Given {
    pub perm1: Vec<i64>,
    pub perm2: Vec<i64>,
    pub m1: Option<Vec<u8>>,
    pub again: Option<Vec<u8>>,
}

pub struct Draw<'a> {
    pub pattern: Pattern,
    pub name: &'a str,
    pub acceleration: f64,
    pub center_fraction: f64,
    pub mode: Mode,
    pub seed: i64,
    pub file_id: &'a str,
    pub given: Option<&'a Given>,
}

/// `(allowed mask, width, sample count)` to the bisected radius.
static RADIUS: Lru<(Vec<u8>, usize, usize)> = Lru::fixed(RADIUS_MEMO);

fn radius(allowed: &[u8], h: usize, w: usize, need: usize) -> Result<f64> {
    let r = RADIUS.get_or_make((allowed.to_vec(), w, need), || {
        let bools: Vec<bool> = allowed.iter().map(|&a| a != 0).collect();
        Ok(bisect_radius(&bools, h, w, need, SLOPE))
    })?;
    Ok(*r)
}

impl Draw<'_> {
    fn stream(&self, slice: i64, tag: &str) -> Result<Stream> {
        let id = DrawId::RepMask {
            file_id: self.file_id,
            slice,
            tag,
        };
        id.stream(Item::Int(i128::from(self.seed)))
    }

    fn perm(&self, slice: i64, tag: &str, n: usize) -> Result<Vec<i64>> {
        let mut p = vec![0u64; n];
        self.stream(slice, tag)?.permutation_into(0, &mut p)?;
        Ok(p.into_iter().map(|v| v as i64).collect())
    }

    /// `(M1, M2)` over `(W,)` lines; `M1 ⊆ support`, `M2` carries `~support`.
    pub fn lines(&self, support: &[u8], slice: i64) -> Result<(Vec<u8>, Vec<u8>)> {
        if matches!(self.pattern, Pattern::Equispaced | Pattern::Partial(_)) {
            return self.lattice(support, slice);
        }
        let n = support.len();
        let acs = acs_lines(n, self.center_fraction, AcsRule::RoundOnDc { min: 0 })
            .filter(|&i| support[i] != 0)
            .count();
        let (n_sup, r) = (on(support), self.acceleration);
        let extra = py_round(n_sup as f64 / r) - acs as i64;
        if extra <= 0 {
            return Err(Error::Value(format!(
                "complementary_rep_masking: the {acs} ACS lines fill the {}-line budget of R={} \
                 on {n_sup} supported lines, so the mask would be the ACS alone at R={}. Lower \
                 center_fraction.",
                acs as i64 + extra,
                general(r, 6),
                general(n_sup as f64 / acs.max(1) as f64, 3)
            )));
        }
        let (p1, p2) = match self.given {
            Some(g) => (g.perm1.clone(), g.perm2.clone()),
            None => {
                let rest = n_sup - (acs + extra as usize);
                let n2 = match self.mode {
                    Mode::Independent => n_sup - acs,
                    Mode::Complementary if r > 2.0 => rest,
                    _ => 0,
                };
                (
                    self.perm(slice, "m1", n_sup - acs)?,
                    self.perm(slice, "m2", n2)?,
                )
            }
        };
        rep::pair_1d(support, self.center_fraction, r, self.mode, &p1, &p2)
    }

    /// The `equispaced` or `partial_fourier` pair: only `complementary` above R = 2 draws, from the stream `m2`.
    fn lattice(&self, support: &[u8], slice: i64) -> Result<(Vec<u8>, Vec<u8>)> {
        let (cf, r) = (self.center_fraction, self.acceleration);
        let m1 = match self.pattern {
            Pattern::Partial(p) => p.m1(support, cf)?,
            _ => rep::lattice_1d(support, cf, r)?,
        };
        let perm = match self.given {
            Some(g) => g.perm2.clone(),
            None if self.mode == Mode::Complementary && r > 2.0 => {
                self.perm(slice, "m2", on(support) - on(&m1))?
            }
            None => Vec::new(),
        };
        rep::pair_lattice(support, cf, r, self.mode, m1, &perm)
    }

    fn ordering(&self, h: usize, w: usize) -> Result<(Trajectory, usize)> {
        match self.pattern {
            Pattern::Spiral => {
                traj::golden_spiral_ordering(h, w, traj::REP_SPIRAL_TURNS, traj::REP_SPIRAL_PER_ARM)
            }
            _ => Ok(traj::golden_radial_ordering(h, w)),
        }
    }

    /// One native `M1` draw on the grid from stream `tag`.
    fn m1(&self, grid: &[u8], calib: &[u8], h: usize, count: usize, s: Stream) -> Result<Vec<u8>> {
        let w = grid.len() / h;
        if self.pattern == Pattern::Poisson {
            let allowed: Vec<u8> = grid.iter().zip(calib).map(|(&g, &c)| g & !c & 1).collect();
            let rad = radius(&allowed, h, w, count - on(calib))?;
            let mut seed = [0u64];
            s.fill_u64(0, &mut seed)?;
            let as_bool = |m: &[u8]| m.iter().map(|&v| v != 0).collect::<Vec<bool>>();
            let p = MaskProblem::new(&as_bool(grid), &as_bool(calib), (h, w), count, rad, SLOPE)
                .map_err(Error::Value)?;
            let mut out = vec![false; h * w];
            draw_batch_into(&p, seed[0] >> 1, 0, &mut out, &mut [0]).map_err(Error::Runtime)?;
            return Ok(out.into_iter().map(u8::from).collect());
        }
        let mut u = [0f64];
        s.fill_uniform_f64(0, &mut u)?;
        let ordering = self.ordering(h, w)?;
        rep::trajectory_m1_at(
            &ordering,
            u[0] * std::f64::consts::PI,
            grid,
            calib,
            h,
            count,
        )
    }

    /// `(M1, M2, achieved R)` over the `(H, W)` grid of `support` repeated over `h` rows.
    pub fn grid(&self, support: &[u8], h: usize, slice: i64) -> Result<(Vec<u8>, Vec<u8>, f64)> {
        let (grid, calib) = rep::grid_2d(support, h, self.center_fraction);
        let (n_grid, n_calib, r) = (on(&grid), on(&calib), self.acceleration);
        let count = py_round(n_grid as f64 / r).max(0) as usize;
        if n_calib >= count {
            return Err(Error::Value(format!(
                "complementary_rep_masking: the {n_calib}-bin calibration region fills the \
                 {count}-bin budget of R={} on {n_grid} supported bins, so the mask would be the \
                 calibration region alone at R={}. Lower center_fraction.",
                general(r, 6),
                general(n_grid as f64 / n_calib.max(1) as f64, 3)
            )));
        }
        let m1 = match self.given.and_then(|g| g.m1.clone()) {
            Some(m) => m,
            None => self.m1(&grid, &calib, h, count, self.stream(slice, "m1")?)?,
        };
        let achieved = n_grid as f64 / on(&m1) as f64;
        if (achieved / r - 1.0).abs() > R_TOLERANCE {
            return Err(Error::Value(format!(
                "complementary_rep_masking: {} achieved R={achieved:.3} for a declared R={} (5% \
                 tolerance) on a {h}x{} grid.",
                self.name,
                general(r, 6),
                support.len()
            )));
        }
        let again = match (self.mode, self.given) {
            (Mode::Independent, Some(g)) => g.again.clone(),
            (Mode::Independent, None) => {
                Some(self.m1(&grid, &calib, h, count, self.stream(slice, "m2")?)?)
            }
            _ => None,
        };
        let perm = match (self.mode, self.given) {
            (Mode::Complementary, Some(g)) => g.perm2.clone(),
            (Mode::Complementary, None) if r > 2.0 => {
                let rest = grid
                    .iter()
                    .zip(&m1)
                    .filter(|&(&g, &m)| g != 0 && m == 0)
                    .count();
                self.perm(slice, "m2", rest)?
            }
            _ => Vec::new(),
        };
        let m2 = rep::m2_2d(self.mode, &grid, &calib, &m1, r, again.as_deref(), &perm)?;
        Ok((m1, m2, achieved))
    }
}

#[cfg(test)]
mod tests {
    use super::super::super::rng::derive_seed;
    use super::*;

    #[test]
    fn a_mask_stream_is_keyed_seed_file_slice_tag() {
        let d = Draw {
            pattern: Pattern::Lines,
            name: "cartesian_1d",
            acceleration: 4.0,
            center_fraction: 0.08,
            mode: Mode::Independent,
            seed: -7,
            file_id: "scan_01",
            given: None,
        };
        for (slice, tag) in [(0, "m1"), (12, "m2"), (-1, "perm1")] {
            let items = [
                Item::Str("scan_01"),
                Item::Int(slice.into()),
                Item::Str(tag),
            ];
            let want = derive_seed(Item::Int(-7), "complementary_rep_masking", &items).unwrap();
            assert_eq!(d.stream(slice, tag).unwrap().seed(), want);
        }
    }
}
