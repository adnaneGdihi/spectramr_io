//! The GRAPPA kernels of one mask's lattice, as `grappa_gfactor` and `g_factor_p95` fit them, the
//! lattice itself, and the parts of a fit that `grappa` shares.

use super::super::space::{Norm, Op, num, per};
use super::calib::{Calib, Ops, Systems, Uploaded};
use super::geometry::{Block, Geometry, PERIODS, centre};
use super::grappa_checks::geometry_of;
use super::noise::{classes, systems};
use crate::core::error::{Error, Result};
use crate::solvers::params::Params;
use std::ops::Range;
use std::sync::Arc;

/// Why the lattice kernels of a mask cannot be fitted.
pub(super) enum Unfit {
    /// The calibration block is smaller than the window.
    Block,
    /// The mask outside its block is no lattice.
    Lattice,
    /// Lines of the lattice are unacquired beyond the acquired rectangle.
    Border,
    /// A class of missing points has no sample in the window.
    Sources,
    /// Fewer equations than unknowns without a ridge.
    Ridge { equations: usize, unknowns: usize },
}

/// The lattice a mask follows outside its calibration block.
pub(super) struct Lattice {
    /// The share of the plane on the lattice: `1 / acceleration` where the periods divide it.
    pub fraction: f64,
}

/// The lattice of the mask whose block, window and unsampled points `g` holds.
pub(super) fn lattice_of(
    (h, w): (usize, usize),
    g: &Geometry,
) -> std::result::Result<Lattice, Unfit> {
    if g.patterns.is_empty() {
        return Ok(Lattice { fraction: 1.0 });
    }
    let mut mask = vec![1.0f32; h * w];
    g.patterns
        .iter()
        .flat_map(|p| &p.points)
        .for_each(|&q| mask[q] = 0.0);
    let (mask, (rows, cols)) = (&mask[..], acquired(&mask, (h, w)));
    let period = |d| {
        let zero = |p: &usize| differing(mask, w, g.block, (&rows, &cols), d, *p) == Some(0.0);
        (1..=PERIODS).find(zero).ok_or(Unfit::Lattice)
    };
    let (ph, pw) = (period((1, 0))?, period((0, 1))?);
    let residue = |i: usize, j: usize| (i % ph) * pw + j % pw;
    let mut on = vec![false; ph * pw];
    for i in rows.clone() {
        for j in cols.clone() {
            if mask[i * w + j] != 0.0 && !g.block.holds(i, j) {
                on[residue(i, j)] = true;
            }
        }
    }
    let shift = |a: usize, b: usize| residue(a / pw + b / pw, a % pw + b % pw);
    let first = on.iter().position(|&v| v).ok_or(Unfit::Lattice)?;
    // The sampled residues are a coset of a subgroup: their differences are closed under addition.
    let back = (ph - first / pw) % ph * pw + (pw - first % pw) % pw;
    let sampled: Vec<usize> = (0..ph * pw).filter(|&r| on[r]).collect();
    let group: Vec<usize> = sampled.iter().map(|&r| shift(r, back)).collect();
    let closed = |&a: &usize| group.iter().all(|&b| group.contains(&shift(a, b)));
    if !group.iter().all(closed) {
        return Err(Unfit::Lattice);
    }
    let (wh, ww) = g.window;
    let reached = |r: usize| {
        (0..wh * ww).any(|t| {
            let (i, j) = (
                r / pw + ph * wh + t / ww - wh / 2,
                r % pw + pw * ww + t % ww - ww / 2,
            );
            on[residue(i, j)]
        })
    };
    if !(0..ph * pw).all(reached) {
        return Err(Unfit::Sources);
    }
    let mut total = 0;
    for i in 0..h {
        for j in 0..w {
            if !on[residue(i, j)] {
                continue;
            }
            total += 1;
            if mask[i * w + j] == 0.0 {
                let inside = rows.contains(&i) && cols.contains(&j);
                return Err(if inside {
                    Unfit::Lattice
                } else {
                    Unfit::Border
                });
            }
        }
    }
    Ok(Lattice {
        fraction: total as f64 / (h * w) as f64,
    })
}

/// The rows and columns the acquisition reaches.
pub(super) fn acquired(mask: &[f32], (h, w): (usize, usize)) -> (Range<usize>, Range<usize>) {
    let on = |i: usize, j: usize| mask[i * w + j] != 0.0;
    let extent = |n: usize, any: &dyn Fn(usize) -> bool| {
        let first = (0..n).find(|&k| any(k)).unwrap_or(0);
        first..(0..n).rfind(|&k| any(k)).map_or(0, |k| k + 1)
    };
    let rows = extent(h, &|i| (0..w).any(|j| on(i, j)));
    (rows, extent(w, &|j| (0..h).any(|i| on(i, j))))
}

/// The share of the sample pairs `period` apart along `(di, dj)`, both outside `block`, that differ.
pub(super) fn differing(
    mask: &[f32],
    w: usize,
    block: Block,
    (rows, columns): (&Range<usize>, &Range<usize>),
    (di, dj): (usize, usize),
    period: usize,
) -> Option<f64> {
    let on = |i: usize, j: usize| mask[i * w + j] != 0.0;
    let (mut pairs, mut differ) = (0usize, 0usize);
    for i in rows.clone() {
        for j in columns.clone() {
            let (a, b) = (i + di * period, j + dj * period);
            if rows.contains(&a) && columns.contains(&b) && !block.holds(i, j) && !block.holds(a, b)
            {
                pairs += 1;
                differ += usize::from(on(i, j) != on(a, b));
            }
        }
    }
    (pairs > 0).then(|| differ as f64 / pairs as f64)
}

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
    gram: S::Wide,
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
