//! The parts of a GRAPPA fit that `grappa`, `grappa_gfactor` and `g_factor_p95` share: where the
//! calibration windows come from, the kernels of a mask's lattice and the buffers of the solves.

use super::super::lowrank::dense::Dense;
use super::super::space::{C32, Norm, Op, num, per};
use super::calib::{Calib, Ops, Systems, Uploaded};
use super::geometry::{Block, Geometry, centre};
use super::grappa_checks::geometry_of;
use super::lattice::{Unfit, acquired, lattice_of};
use super::noise::{classes, systems};
use crate::core::error::{Error, Result};
use crate::solvers::params::Params;
use std::ops::Range;
use std::sync::Arc;

/// Where the calibration windows come from.
pub(super) struct Source<'a, V> {
    pub data: &'a V,
    /// The plane of separate calibration data, all of it sampled; `None` for the block of the data's
    /// own mask.
    pub apart: Option<(usize, usize)>,
    /// Whether every item has the same calibration data.
    pub shared: bool,
}

impl<'a, V> Source<'a, V> {
    /// The data's own block.
    pub fn own(data: &'a V) -> Self {
        Source {
            data,
            apart: None,
            shared: false,
        }
    }

    pub fn calib(&self, coils: usize, plane: (usize, usize), g: &Geometry) -> Calib {
        let (plane, block) = match self.apart {
            Some((height, width)) => {
                let all = Block {
                    top: 0,
                    left: 0,
                    height,
                    width,
                };
                ((height, width), all)
            }
            None => (plane, g.block),
        };
        Calib {
            coils,
            plane,
            window: g.window,
            block,
        }
    }
}

/// The share of a row or column that may be zero in every coil between two samples: a noise-free
/// phantom has a few such zeros, a lattice of every second point half a line of them.
const ZEROS: f64 = 0.25;

/// Why the `(coils, h, w)` calibration `v` is not fully sampled, given the largest `window` it is
/// read with. A sample is what is nonzero in some coil. Zeros around the samples are padding.
/// Without any sample there is nothing to judge, and the fit reports the item as nonfinite.
pub(super) fn unsampled(
    v: &[C32],
    (h, w): (usize, usize),
    window: (usize, usize),
) -> Option<String> {
    let mut on = vec![0.0f32; h * w];
    for plane in v.chunks(h * w) {
        for (on, z) in on.iter_mut().zip(plane) {
            if z.re != 0.0 || z.im != 0.0 {
                *on = 1.0;
            }
        }
    }
    let (rows, cols) = acquired(&on, (h, w));
    if rows.is_empty() {
        return None;
    }
    if rows.len() < window.0 || cols.len() < window.1 {
        return Some(format!(
            "its samples span {} x {}, less than the window {} x {}",
            rows.len(),
            cols.len(),
            window.0,
            window.1
        ));
    }
    let judge = |what: &str, at: usize, line: &mut dyn Iterator<Item = bool>, len: usize| {
        let (mut first, mut last, mut count) = (None, 0, 0);
        for k in line.enumerate().filter(|v| v.1).map(|v| v.0) {
            first = first.or(Some(k));
            (last, count) = (k, count + 1);
        }
        match first {
            None => Some(format!(
                "{what} {at} is zero in every coil, between sampled ones"
            )),
            Some(first) => {
                let zeros = last + 1 - first - count;
                (zeros as f64 >= ZEROS * len as f64).then(|| {
                    format!("{what} {at} is zero in every coil at {zeros} of {len} samples")
                })
            }
        }
    };
    let set = |i: usize, j: usize| on[i * w + j] != 0.0;
    let row = |i| judge("row", i, &mut cols.clone().map(|j| set(i, j)), cols.len());
    let column = |j| {
        judge(
            "column",
            j,
            &mut rows.clone().map(|i| set(i, j)),
            rows.len(),
        )
    };
    (cols.clone().find_map(column)).or_else(|| rows.clone().find_map(row))
}

/// Refuses calibration data that are not fully sampled: their zeros would be fitted as signal, and
/// the kernels shrink towards zero filling without any sign of it. One host read on CUDA.
pub(super) fn sampled<S: Dense>(
    s: &S,
    method: &str,
    v: &S::Vector,
    (coils, h, w): (usize, usize, usize),
    window: (usize, usize),
) -> Result<()> {
    let Some(v) = s.fetch_vector(v)? else {
        return Ok(());
    };
    for (item, v) in v.chunks(coils * h * w).enumerate() {
        if let Some(why) = unsampled(v, (h, w), window) {
            return Err(Error::Value(format!(
                "{method}: calibration {item} is not fully sampled: {why}"
            )));
        }
    }
    Ok(())
}

/// The calibration and the kernels of every class of missing points of `g`'s lattice.
pub(super) fn kernels<V>(
    source: &Source<V>,
    coils: usize,
    plane: (usize, usize),
    g: &Geometry,
    lam: f64,
) -> std::result::Result<(Calib, Systems), Unfit> {
    let calib = source.calib(coils, plane, g);
    if calib.block.height < g.window.0 || calib.block.width < g.window.1 {
        return Err(Unfit::Block);
    }
    // A class without sources would pass for a lower acceleration.
    if let Err(Unfit::Sources) = lattice_of(plane, g) {
        return Err(Unfit::Sources);
    }
    let sys = systems(&calib, &classes(g).ok_or(Unfit::Lattice)?);
    if lam == 0.0 && calib.equations() < sys.largest() {
        return Err(Unfit::Ridge {
            equations: calib.equations(),
            unknowns: sys.largest(),
        });
    }
    Ok((calib, sys))
}

/// The geometry of the first `count` planes of `masks`; errors name `method`. Without calibration
/// data `apart`, a mask needs a block.
pub(super) fn geometries(
    (method, apart): (&str, Option<(usize, usize)>),
    masks: &[f32],
    count: usize,
    plane: (usize, usize),
    p: &Params,
) -> Result<Vec<Arc<Geometry>>> {
    let one = |mask| {
        if apart.is_none() {
            centre(method, mask, plane)?;
        }
        let geo = geometry_of(mask, plane, p)?;
        let window = geo.window;
        let (what, (height, width)) = match apart {
            Some(size) => ("calibration array", size),
            None => (
                "fully sampled centre block",
                (geo.block.height, geo.block.width),
            ),
        };
        if height < window.0 || width < window.1 {
            return Err(Error::Value(format!(
                "{method}: the {what} is {height} x {width}, smaller than the window {} x {}",
                window.0, window.1
            )));
        }
        Ok(geo)
    };
    masks
        .chunks(plane.0 * plane.1)
        .take(count)
        .map(one)
        .collect()
}

/// The buffers of the fits of several masks, sized for the largest.
pub(super) struct Buffers<S: Ops> {
    pub gram: S::Wide,
    scratch: S::Wide,
    windows: S::Wide,
    /// The window whose Gram matrix of shared calibration data `gram` holds.
    held: Option<(usize, usize)>,
    pub weights: S::Vector,
}

impl<S: Ops> Buffers<S> {
    pub fn new(s: &S, calibs: &[Calib], syses: &[Systems]) -> Result<Self> {
        let gram = calibs.iter().map(|c| c.unknowns() * c.unknowns()).max();
        let weights = syses.iter().map(Systems::weights).max();
        Ok(Buffers {
            gram: s.wide(gram.unwrap_or(0))?,
            scratch: s.solve_scratch(syses)?,
            windows: s.gram_scratch(calibs)?,
            held: None,
            weights: s.vector(weights.unwrap_or(0))?,
        })
    }

    /// The Gram matrix of the items' blocks, then the ridge solves into `weights`.
    pub fn solve(
        &mut self,
        s: &S,
        calib: &Calib,
        (sys, ids): (&Systems, &Uploaded<S::Indices>),
        items: Range<usize>,
        source: &Source<S::Vector>,
        lam: f64,
    ) -> Result<()> {
        let y = source.data;
        if !source.shared {
            s.calib_gram(calib, items.clone(), y, &mut self.windows, &mut self.gram)?;
        } else if self.held != Some(calib.window) {
            s.calib_gram(calib, 0..1, y, &mut self.windows, &mut self.gram)?;
            s.share_wide(calib.unknowns() * calib.unknowns(), &mut self.gram)?;
            self.held = Some(calib.window);
        }
        self.solve_held(s, calib, (sys, ids), items, lam)
    }

    /// The ridge solves with the Gram matrices `gram` holds.
    pub fn solve_held(
        &mut self,
        s: &S,
        calib: &Calib,
        (sys, ids): (&Systems, &Uploaded<S::Indices>),
        items: Range<usize>,
        lam: f64,
    ) -> Result<()> {
        s.ridge_solve(
            (sys, ids),
            (calib.unknowns(), lam),
            items,
            &self.gram,
            &mut self.scratch,
            &mut self.weights,
        )
    }
}

/// Raises the items' `state` to nonfinite where `weights` are not finite. A later mask's peak does
/// not reach the items of an earlier one.
pub(super) fn watch<S: Ops>(s: &S, weights: &S::Vector, state: &S::Scalars) -> Result<()> {
    let peak = s.scalars(0.0)?;
    s.measure(Norm::Peak, (1, 1), (0, 0), weights, &peak)?;
    let found = s.scalars(0.0)?;
    s.map(Op::Within, per(&peak), num(f64::MAX), &found)?;
    s.map(Op::Max, per(state), per(&found), state)
}
