//! Nonlinear GRAPPA (Chang, Liang and Ying 2012, Eq. 18): beside the coils' samples `a` in the
//! window a kernel reads 1, `a^2` and the products `a(s) a(s + 1)` and `a(s) a(s + 2)` along the
//! lines, both factors in the window. The fit stays linear in the weights.

use super::Ops;
use super::geometry::Geometry;
use super::grappa::offsets;
use super::raster::Raster;
use super::stencil::{Factor, Plan, Room, wrap};
use crate::core::error::{Error, Result};
use crate::solvers::fit::Ops as Fill;
use crate::solvers::methods::Inputs;
use crate::solvers::space::{Op, num, per};
use std::sync::Arc;

/// The products a sample enters: with the one this many samples on along its line.
const AHEAD: [usize; 3] = [0, 1, 2];
/// Channels per coil: the sample and its products.
pub(super) const KINDS: usize = 1 + AHEAD.len();

/// The taps of the window from which the tap `ahead` samples on is still in it.
fn reaches(t: usize, ww: usize, along_rows: bool, ahead: usize, taps: &[usize]) -> bool {
    let to = if along_rows {
        t + ahead * ww
    } else {
        t + ahead
    };
    (along_rows || t % ww + ahead < ww) && taps.binary_search(&to).is_ok()
}

/// The unknowns of a kernel with the sampled `taps`.
pub(super) fn unknowns(taps: &[usize], ww: usize, along_rows: bool, coils: usize) -> usize {
    1 + coils * sources(taps, ww, along_rows).count()
}

/// `(tap, kind)` of every source channel.
fn sources(
    taps: &[usize],
    ww: usize,
    along_rows: bool,
) -> impl Iterator<Item = (usize, usize)> + '_ {
    taps.iter().flat_map(move |&t| {
        (0..KINDS)
            .filter(move |&k| k == 0 || reaches(t, ww, along_rows, AHEAD[k - 1], taps))
            .map(move |k| (t, k))
    })
}

fn plan(g: &Geometry, coils: usize, plane: (usize, usize), along_rows: bool) -> Plan {
    let (hw, (wh, ww)) = (plane.0 * plane.1, g.window);
    let centre = wh * ww / 2;
    let mut used: Vec<usize> = g.patterns.iter().flat_map(|p| p.taps.clone()).collect();
    used.push(centre);
    used.sort_unstable();
    used.dedup();
    let (tap, planes) = (offsets(g.window, plane.1), KINDS * coils);
    let place = |k: usize| wrap((k * hw) as isize);
    let mut columns: Vec<u32> = (used.iter())
        .flat_map(|&t| (0..planes).map(move |k| (t, k)))
        .map(|(t, k)| tap[t].wrapping_add(place(k)))
        .collect();
    let one = columns.len();
    columns.push(place(planes));
    let column =
        |t: usize, k: usize, c: usize| used.binary_search(&t).unwrap_or(0) * planes + k * coils + c;
    let mut out = Plan::new(columns, (0..coils).map(place).collect());
    for p in g.patterns.iter().filter(|p| !p.taps.is_empty()) {
        let own = sources(&p.taps, ww, along_rows);
        let own = own.flat_map(|(t, k)| (0..coils).map(move |c| (t, k, c)));
        let own = own.map(|(t, k, c)| column(t, k, c));
        out.push(
            own.chain([one]),
            (0..coils).map(|c| column(centre, 0, c)),
            p.points.iter().copied(),
        );
    }
    let b = g.block;
    for i in b.top..b.top + (b.height + 1).saturating_sub(wh) {
        let row = (b.left..b.left + (b.width + 1).saturating_sub(ww)).map(|j| (i, j));
        let at = row.map(|(i, j)| ((i + wh / 2) * plane.1 + j + ww / 2) as u32);
        out.origins.extend(at);
    }
    out
}

/// The root mean square of the `n` elements per item of `x`.
fn rms<S: Ops>(s: &S, x: &S::Vector, n: usize, out: &S::Scalars) -> Result<()> {
    s.dot(x, x, out)?;
    s.map(Op::Div, per(out), num(n as f64), out)?;
    s.map(Op::Sqrt, per(out), num(0.0), out)
}

/// Fills the unsampled points of `x`, which holds the sampled ones and 0.
pub(super) fn run<S: Ops + Fill>(
    s: &S,
    i: &Inputs<S>,
    (geos, lam): (&[Arc<Geometry>], f64),
    x: &mut S::Vector,
    state: &S::Scalars,
) -> Result<()> {
    let c = i.coils;
    let (plane, hw, n) = ((c.grid.h, c.grid.w), c.grid.plane(), c.data());
    let mut plans = Vec::with_capacity(geos.len());
    // Along the lines, or along the rows of a mask of points.
    let along: Vec<bool> = (geos.iter().zip(i.geometry.chunks(hw)))
        .map(|(_, mask)| Raster::new(mask, plane).is_some_and(|r| r.line_step == 1))
        .collect();
    let rows = along.first().is_some_and(|v| *v);
    if along.iter().any(|v| *v != rows) {
        return Err(Error::Value(
            "grappa: kernel=\"polynomial\" needs the lines of every mask of one call along the \
             same axis; solve the others apart"
                .into(),
        ));
    }
    let (ahead, run) = if rows { (plane.1, hw) } else { (1, plane.1) };
    for g in geos {
        let p = plan(g, c.coils, plane, rows);
        p.determined("grappa", lam)?;
        plans.push(p);
    }
    let channels = KINDS * c.coils + 1;
    let (mut all, mut one) = (s.vector(channels * hw)?, s.vector(n)?);
    let (size, scale) = (s.scalars(0.0)?, s.scalars(0.0)?);
    s.fill(1.0, &mut all)?;
    rms(s, x, n, &size)?;
    s.map(Op::Div, num(1.0), per(&size), &scale)?;
    s.products((c.coils, hw), Factor::Nothing, per(&scale), x, 0, &mut one)?;
    s.products((c.coils, hw), Factor::Nothing, num(1.0), &one, 0, &mut all)?;
    let mut filled = s.vector(n)?;
    for (k, d) in AHEAD.iter().enumerate() {
        let f = Factor::Ahead {
            ahead: d * ahead,
            run,
        };
        s.products((c.coils, hw), f, num(1.0), &one, 0, &mut filled)?;
        rms(s, &filled, n, &scale)?;
        s.map(Op::Div, num(1.0), per(&scale), &scale)?;
        s.products(
            (c.coils, hw),
            f,
            per(&scale),
            &one,
            (k + 1) * c.coils,
            &mut all,
        )?;
    }
    s.zero(&mut filled)?;
    let mut room = Room::new(s, &plans.iter().collect::<Vec<_>>())?;
    for (m, p) in plans.iter().enumerate().filter(|p| p.1.sys.count() > 0) {
        let items = if plans.len() == 1 {
            0..c.grid.items
        } else {
            m..m + 1
        };
        room.fit(s, p, items, (&all, lam), &mut filled, state)?;
    }
    s.axpby(per(&size), &filled, num(1.0), x)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Both factors of a product are in the window: the last columns lack one or two kinds.
    #[test]
    fn products_stay_in_the_window() {
        // Rows 0 and 2 of a 3 x 4 window, lines along the rows.
        let taps = [0, 1, 2, 3, 8, 9, 10, 11];
        let of = |k: usize| {
            sources(&taps, 4, false)
                .filter(|s| s.1 == k)
                .map(|s| s.0)
                .collect::<Vec<_>>()
        };
        assert_eq!(of(0), taps);
        assert_eq!(of(1), taps);
        assert_eq!(of(2), [0, 1, 2, 8, 9, 10]);
        assert_eq!(of(3), [0, 1, 8, 9]);
        assert_eq!(unknowns(&taps, 4, false, 5), 1 + 5 * 26);
        // Columns 0 and 2 of a 4 x 3 window, lines along the columns.
        let taps = [0, 2, 3, 5, 6, 8, 9, 11];
        let next: Vec<usize> = sources(&taps, 3, true)
            .filter(|s| s.1 == 2)
            .map(|s| s.0)
            .collect();
        assert_eq!(next, [0, 2, 3, 5, 6, 8]);
    }
}
