//! PRUNO's kernels on the coils beside their mirrored conjugates, `z = [x, xv]` with
//! `xv(k) = conj x(-k)` (AC-LORAKS), and the normal operator of both forms. `-k` is taken about
//! each item's k-space peak ([`crate::solvers::lowrank`]).
//!
//! The mirrored solve's unknown is `u = [x, v]`, `v` the values of `xv` whose partner is off the
//! grid: `z = E u`, and `E^H M_z E / 2` is what [`Mirror::fold`] of `M_z E u` returns.

use super::nullspace::Ops;
use super::pruno;
use super::spirit_op::Spirit;
use crate::core::error::Result;
use crate::solvers::lowrank::dense::Hankel;
use crate::solvers::lowrank::{Around, centres, opposite};
use crate::solvers::methods::{Inputs, Record, Stat};
use crate::solvers::space::{Coils, Grid, Lead, per};

/// The planes of a mirrored solve, `(items, 2, h, w)` each: the mask's samples whose mirror is in
/// it too, the free values of `u`, and its `x` half.
pub(super) struct Planes {
    pub symmetric: Vec<f32>,
    pub free: Vec<f32>,
    pub own: Vec<f32>,
}

impl Planes {
    pub fn new(geometry: &[f32], g: &Hankel, centres: &[(usize, usize)]) -> Self {
        let plane = g.h * g.w;
        let masks = geometry.len() / plane;
        let mut p = Planes {
            symmetric: Vec::with_capacity(centres.len() * plane),
            free: Vec::with_capacity(2 * centres.len() * plane),
            own: Vec::with_capacity(2 * centres.len() * plane),
        };
        for (item, &centre) in centres.iter().enumerate() {
            let mask = &geometry[(item % masks) * plane..][..plane];
            let partner =
                |e: usize| opposite(g, centre, e / g.w, e % g.w).map(|(r, q)| r * g.w + q);
            (p.symmetric).extend((0..plane).map(|e| partner(e).map_or(0.0, |m| mask[e] * mask[m])));
            p.free.extend(mask.iter().map(|v| 1.0 - v));
            (p.free).extend((0..plane).map(|e| f32::from(partner(e).is_none())));
            p.own.extend(std::iter::repeat_n(1.0, plane));
            p.own.extend(std::iter::repeat_n(0.0, plane));
        }
        p
    }
}

pub(super) struct Mirrored<S: Ops> {
    /// The plane and coils of `x`, with a one-tap window.
    pub g: Hankel,
    /// `u` as two frames of the coils, so one mask plane can hold each half.
    pub halves: Coils,
    pub row: S::Scalars,
    pub col: S::Scalars,
    pub free: (S::Weights, Lead),
    pub held: S::Vector,
    pub z: S::Vector,
    pub w: S::Vector,
}

/// The view of `u` for the coils `c` of `x`.
pub(super) fn halves(c: Coils) -> Coils {
    Coils {
        grid: Grid {
            frames: 2,
            ..c.grid
        },
        ..c
    }
}

/// The operator of the mirrored solve and its starting point `[data, 0]`, from each item's peak.
pub(super) fn setup<S: Ops>(
    s: &S,
    i: &Inputs<S>,
    data: &S::Vector,
    (window, threshold): ((usize, usize), f64),
    rec: &Record<S>,
) -> Result<(Normal<S>, S::Vector)> {
    let c = i.coils;
    let grid = (c.grid.h / 2, c.grid.w / 2);
    // One tap: stack ignores it, and fold then takes the plain mean of the halves.
    let g = Hankel {
        coils: c.coils,
        h: c.grid.h,
        w: c.grid.w,
        kernel: (1, 1),
    };
    let (row, col) = (s.scalars(grid.0 as f64)?, s.scalars(grid.1 as f64)?);
    let masked = (&c, i.mask.1, i.geometry);
    let at = (&row, &col);
    let found = centres(s, "ac_loraks", &g, Around::Block, masked, data, at)?;
    rec.put(s, Stat::MirrorRow, per(&row))?;
    rec.put(s, Stat::MirrorColumn, per(&col))?;
    let centres = (found.clone()).unwrap_or_else(|| vec![grid; c.grid.items]);
    let mut planes = Planes::new(i.geometry, &g, &centres);
    if found.is_none() {
        // Measuring: the mask holds any block the symmetric set can, so its scratch is enough.
        let masks = i.geometry.chunks(g.h * g.w);
        let count = masks.len();
        planes.symmetric = (masks.cycle().take(centres.len().max(count)))
            .flatten()
            .copied()
            .collect();
    }
    let lead = Lead {
        items: c.grid.items,
        frames: 2,
    };
    let free = (s.weights(&planes.free)?, lead);
    let own = s.weights(&planes.own)?;
    let both = Coils {
        coils: 2 * c.coils,
        ..c
    };
    let (mut z, mut start) = (s.vector(both.data())?, s.vector(both.data())?);
    s.zero(&mut start)?;
    s.stack(&g, at, data, &start, &mut z)?;
    let stacked = Some((&z, planes.symmetric.as_slice(), centres.as_slice()));
    let m = pruno::matrices(s, i, ("ac_loraks", both), (window, threshold), stacked)?;
    pruno::null_space_found(s, "ac_loraks", &m, &z, threshold)?;
    s.copy(&z, &mut start)?;
    s.weigh(&halves(c), (&own, lead), &mut start)?;
    let held = s.vector(both.data())?;
    let w = s.vector(both.data())?;
    let mirror = Mirrored {
        g,
        halves: halves(c),
        row,
        col,
        free,
        held,
        z,
        w,
    };
    let normal = Normal {
        spirit: Spirit::new(s, both, m, None)?,
        mirror: Some(mirror),
    };
    Ok((normal, start))
}

/// `out = P M x`, or `P M P x`, `P` the free values.
pub(super) struct Normal<S: Ops> {
    pub spirit: Spirit<S>,
    pub mirror: Option<Mirrored<S>>,
}

impl<S: Ops> Normal<S> {
    pub fn apply(
        &mut self,
        s: &S,
        x: &S::Vector,
        (free, whole): (bool, bool),
        out: &mut S::Vector,
    ) -> Result<()> {
        let Some(m) = &mut self.mirror else {
            return self.spirit.normal_matrix(s, x, (free, whole), out);
        };
        let weights = (&m.free.0, m.free.1);
        s.copy(x, &mut m.held)?;
        if free {
            s.weigh(&m.halves, weights, &mut m.held)?;
        }
        s.stack(&m.g, (&m.row, &m.col), &m.held, &m.held, &mut m.z)?;
        self.spirit
            .normal_matrix(s, &m.z, (false, true), &mut m.w)?;
        s.fold(&m.g, (&m.row, &m.col), &m.w, out)?;
        if !whole {
            s.weigh(&m.halves, weights, out)?;
        }
        Ok(())
    }
}
