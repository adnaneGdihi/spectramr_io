//! What a sampling mask costs in noise: the outer reduction against the coil count before a solve,
//! and the g-factor of the interpolation weights fitted on the data (Breuer 2009).

use super::calib::{Calib, Ops, Systems, upload};
use super::geometry::{Geometry, Pattern};
use crate::core::error::Result;
use crate::solvers::gfactor::reduction;
use crate::solvers::measure::{lines, profiles};
use crate::solvers::meta::{Limit, Look, QualityReq};
use crate::solvers::space::Coils;

/// Not from SPEC. M4Raw, three slices of one subject (4 coils): at most 1.61 at R = 2, which
/// halves the zero-filled error at best, and from 1.78 at R = 3, which does not beat it.
const LIMIT: f64 = 1.7;
/// The side of the pixel grid, and of the central samples the coil combination is taken from.
pub const GRID: usize = 32;

/// Filled by the caller from the solve's `g_factor_p95`: it needs the data, not only the mask.
pub const G_FACTOR: QualityReq =
    QualityReq::new("g_factor_p95", Limit::AtMost(LIMIT), |_| f64::NAN);

/// Uniform undersampling beyond the coil count cannot be unfolded by any weights.
pub const REDUCTION: QualityReq =
    QualityReq::new("reduction_over_coils", Limit::AtMost(1.0), over_coils).raises();

pub(super) fn over_coils(l: &Look) -> f64 {
    let Some(along) = lines(l.mask, l.plane) else {
        return f64::NAN;
    };
    let (p, n) = profiles(l.mask, l.plane, along);
    let most = p.chunks(n).map(reduction).max().unwrap_or(1);
    most as f64 / l.coils as f64
}

/// One pattern per class of missing points of the lattice the mask follows outside its block:
/// the most frequent patterns whose taps do not overlap. None where they hold under half of the
/// unsampled points, so no lattice describes the mask.
fn classes(g: &Geometry) -> Option<Vec<&Pattern>> {
    let mut order: Vec<&Pattern> = g.patterns.iter().filter(|p| !p.taps.is_empty()).collect();
    order.sort_by_key(|p| std::cmp::Reverse(p.points.len()));
    let largest = order.first()?.points.len();
    let mut taken = vec![false; g.window.0 * g.window.1];
    let mut out = Vec::new();
    for p in order {
        if 4 * p.points.len() < largest || p.taps.iter().any(|&t| taken[t]) {
            continue;
        }
        p.taps.iter().for_each(|&t| taken[t] = true);
        out.push(p);
    }
    let held: usize = out.iter().map(|p| p.points.len()).sum();
    let all: usize = g.patterns.iter().map(|p| p.points.len()).sum();
    (2 * held >= all).then_some(out)
}

/// The weights to all coils of each pattern of `found`, in one [`Systems`].
pub fn systems(c: &Calib, found: &[&Pattern]) -> Systems {
    let mut sys = Systems::new(c.coils);
    for p in found {
        let sources = (p.taps.iter()).flat_map(|&t| (0..c.coils).map(move |k| c.column(t, k)));
        sys.push(sources, (0..c.coils).map(|k| c.column(c.centre(), k)));
    }
    sys
}

/// Per item, the 95th percentile of the g-factor over the object, NaN where it says nothing. `geo`
/// holds one entry per mask.
pub fn amplification<S: Ops>(
    s: &S,
    coils: Coils,
    y: &S::Vector,
    geo: &[std::sync::Arc<Geometry>],
    lam: f64,
) -> Result<S::Scalars> {
    let out = s.scalars(f64::NAN)?;
    let plane = (coils.grid.h, coils.grid.w);
    let mut fits = Vec::new();
    for (m, g) in geo.iter().enumerate() {
        let calib = Calib {
            coils: coils.coils,
            plane,
            window: g.window,
            block: g.block,
        };
        if g.block.height < g.window.0 || g.block.width < g.window.1 {
            continue;
        }
        let Some(found) = classes(g) else {
            continue;
        };
        let sys = systems(&calib, &found);
        if lam == 0.0 && calib.equations() < sys.largest() {
            continue;
        }
        fits.push((m, calib, sys));
    }
    if fits.is_empty() {
        return Ok(out);
    }
    let calibs: Vec<Calib> = fits.iter().map(|f| f.1).collect();
    let syses: Vec<Systems> = fits.iter().map(|f| f.2.clone()).collect();
    let most = |f: fn(&(usize, Calib, Systems)) -> usize| fits.iter().map(f).max().unwrap_or(0);
    let mut gram = s.wide(most(|f| f.1.unknowns() * f.1.unknowns()))?;
    let mut scratch = s.solve_scratch(&syses)?;
    let mut windows = s.gram_scratch(&calibs)?;
    let mut weights = s.vector(most(|f| f.2.weights()))?;
    let mut probe = s.wide(GRID * GRID * (coils.coils + 1))?;
    let items = coils.grid.items;
    for (m, calib, sys) in &fits {
        let range = if geo.len() == 1 { 0..items } else { *m..*m + 1 };
        let (ids, u) = (upload(s, sys)?, calib.unknowns());
        s.calib_gram(calib, range.clone(), y, &mut windows, &mut gram)?;
        s.ridge_solve(
            (sys, &ids),
            (u, lam),
            range.clone(),
            &gram,
            &mut scratch,
            &mut weights,
        )?;
        s.amplification(calib, (sys, &ids), range, y, &weights, &mut probe, &out)?;
    }
    Ok(out)
}
