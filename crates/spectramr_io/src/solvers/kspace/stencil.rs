//! Ridge-fitted linear combinations over arbitrary flat offsets: the taps of a kernel may lie in
//! other frames, in channels made from the coils or outside a rectangle, which the plane windows of
//! [`calib`](super::calib) do not hold. The solves are [`calib::Ops::ridge_solve`].

use super::calib::{self, Systems, upload};
use super::fitting::watch;
use crate::core::error::{Error, Result};
use crate::solvers::space::Coef;
use std::collections::HashMap;
use std::ops::Range;

/// What a product channel multiplies a sample by.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Factor {
    Nothing,
    /// The sample of the same coil `ahead` elements further on, 0 beyond its run of `run` elements.
    Ahead {
        ahead: usize,
        run: usize,
    },
}

/// The backend's part. Offsets are flat, within one item, as two's complement; `items` is the range
/// one mask covers and every buffer is indexed by the absolute item.
pub trait Ops: calib::Ops {
    /// The scratch of [`Ops::stencil_gram`] for at most `entries` = columns times origins.
    fn stencil_scratch(&self, entries: usize) -> Result<Self::Wide>;
    /// `gram[item] = A^H A`, `A[r, j] = y[origins[r] + columns[j]]`.
    fn stencil_gram(
        &self,
        origins: (&Self::Indices, usize),
        columns: (&Self::Indices, usize),
        items: Range<usize>,
        y: &Self::Vector,
        scratch: &mut Self::Wide,
        gram: &mut Self::Wide,
    ) -> Result<()>;
    /// `out[outs[o] + points[q]] = sum_j W[o, j] y[points[q] + columns[source_j]]` with `W` of
    /// system `which[q]` of `sys`; equal `which` are neighbours.
    #[allow(clippy::too_many_arguments)]
    fn stencil_fill(
        &self,
        sys: (&Systems, &calib::Uploaded<Self::Indices>),
        columns: &Self::Indices,
        points: (&Self::Indices, &Self::Indices, usize),
        outs: &Self::Indices,
        items: Range<usize>,
        y: &Self::Vector,
        weights: &Self::Vector,
        out: &mut Self::Vector,
    ) -> Result<()>;
    /// `out[c] = conj(m_k) m_c`, plane by plane, over the coils `c` of the maps `m` and, last, a
    /// uniform channel of ones; `k = coils` is that channel. Maps of one lead serve every item.
    fn coil_products(
        &self,
        coils_k: (usize, usize),
        maps_leads: (&Self::Vector, usize),
        out: &mut Self::Vector,
    ) -> Result<()>;
    /// The rows of channel `k` of the Gram matrix of modulated maps: `gram[a n + k, b n + c] =
    /// cross[c][lags[a, b]]` for `n` channels and `taps` taps `a`, `b`.
    fn lag_gram(
        &self,
        channels_k_taps: (usize, usize, usize),
        lags: &Self::Indices,
        cross: &Self::Vector,
        gram: &mut Self::Wide,
    ) -> Result<()>;
    /// `out` = the coils and, last, their composite `sum_c n_c y_c`: `n` as given, `(coils)` per
    /// item, else the phase that makes sample `centre` of every coil real and positive.
    fn compose(
        &self,
        coils_centre: (usize, usize),
        n: Option<&Self::Vector>,
        y: &Self::Vector,
        out: &mut Self::Vector,
    ) -> Result<()>;
    /// `out[at + c][p] = k y_c[p] f`, `f` by [`Factor`], for `coils` planes of `hw`.
    fn products(
        &self,
        coils_hw: (usize, usize),
        f: Factor,
        k: Coef<Self::Scalars>,
        y: &Self::Vector,
        at: usize,
        out: &mut Self::Vector,
    ) -> Result<()>;
}

/// A signed offset as [`Ops`] takes it.
pub fn wrap(offset: isize) -> u32 {
    offset as i32 as u32
}

/// Points grouped by the taps they see, in the order of each group's first point.
pub fn grouped(points: impl Iterator<Item = (Vec<usize>, usize)>) -> Vec<(Vec<usize>, Vec<usize>)> {
    let mut at: HashMap<Vec<usize>, usize> = HashMap::new();
    let mut out: Vec<(Vec<usize>, Vec<usize>)> = Vec::new();
    for (taps, p) in points {
        let next = out.len();
        let k = *at.entry(taps).or_insert(next);
        if k == next {
            out.push((Vec::new(), Vec::new()));
        }
        out[k].1.push(p);
    }
    at.into_iter().for_each(|(taps, k)| out[k].0 = taps);
    out
}

/// One set of kernels: its columns, the systems over them and the points each system fills.
#[derive(Clone, Debug)]
pub struct Plan {
    /// The flat offset of each column from a point.
    pub columns: Vec<u32>,
    pub sys: Systems,
    pub points: Vec<u32>,
    pub which: Vec<u32>,
    /// Where the calibration windows sit; empty when the Gram matrix has another source.
    pub origins: Vec<u32>,
    /// The flat offset of each target of the output from a point.
    pub outs: Vec<u32>,
}

impl Plan {
    pub fn new(columns: Vec<u32>, outs: Vec<u32>) -> Self {
        Plan {
            columns,
            sys: Systems::new(outs.len()),
            points: vec![],
            which: vec![],
            origins: vec![],
            outs,
        }
    }

    /// Adds a system and the points it fills.
    pub fn push(
        &mut self,
        sources: impl Iterator<Item = usize>,
        targets: impl Iterator<Item = usize>,
        points: impl Iterator<Item = usize>,
    ) {
        let k = self.sys.count() as u32;
        self.sys
            .push(sources.map(|v| v as u32), targets.map(|v| v as u32));
        self.points.extend(points.map(|v| v as u32));
        self.which.resize(self.points.len(), k);
    }

    /// An error where a fit without a ridge has fewer equations than unknowns.
    pub fn determined(&self, method: &str, lam: f64) -> Result<()> {
        let (rows, n) = (self.origins.len(), self.sys.largest());
        if lam == 0.0 && rows < n {
            return Err(Error::Value(format!(
                "{method}: {rows} calibration windows for {n} unknowns need lam > 0"
            )));
        }
        Ok(())
    }
}

/// The buffers of several plans, sized for the largest.
pub struct Room<S: Ops> {
    pub gram: S::Wide,
    windows: S::Wide,
    solves: S::Wide,
    weights: S::Vector,
}

impl<S: Ops> Room<S> {
    pub fn new(s: &S, plans: &[&Plan]) -> Result<Self> {
        let most = |f: &dyn Fn(&Plan) -> usize| plans.iter().map(|p| f(p)).max().unwrap_or(0);
        let syses: Vec<Systems> = plans.iter().map(|p| p.sys.clone()).collect();
        Ok(Room {
            gram: s.wide(most(&|p| p.columns.len().pow(2)))?,
            windows: s.stencil_scratch(most(&|p| p.columns.len() * p.origins.len()))?,
            solves: s.solve_scratch(&syses)?,
            weights: s.vector(most(&|p| p.sys.weights()))?,
        })
    }

    /// Fits `p` on its windows of `y` and fills its points of `out` from `y`.
    pub fn fit(
        &mut self,
        s: &S,
        p: &Plan,
        items: Range<usize>,
        (y, lam): (&S::Vector, f64),
        out: &mut S::Vector,
        state: &S::Scalars,
    ) -> Result<()> {
        let (origins, columns) = (s.indices(&p.origins)?, s.indices(&p.columns)?);
        s.stencil_gram(
            (&origins, p.origins.len()),
            (&columns, p.columns.len()),
            items.clone(),
            y,
            &mut self.windows,
            &mut self.gram,
        )?;
        self.fill(s, p, items, (y, lam), out, state)
    }

    /// [`Room::fit`] with the Gram matrix `gram` already holds.
    pub fn fill(
        &mut self,
        s: &S,
        p: &Plan,
        items: Range<usize>,
        (y, lam): (&S::Vector, f64),
        out: &mut S::Vector,
        state: &S::Scalars,
    ) -> Result<()> {
        let ids = upload(s, &p.sys)?;
        s.ridge_solve(
            (&p.sys, &ids),
            (p.columns.len(), lam),
            items.clone(),
            &self.gram,
            &mut self.solves,
            &mut self.weights,
        )?;
        watch(s, &self.weights, state)?;
        let columns = s.indices(&p.columns)?;
        let (points, which) = (s.indices(&p.points)?, s.indices(&p.which)?);
        s.stencil_fill(
            (&p.sys, &ids),
            &columns,
            (&points, &which, p.points.len()),
            &s.indices(&p.outs)?,
            items,
            y,
            &self.weights,
            out,
        )
    }
}

/// The Gram matrix of maps seen through the taps `at = (row, column)`, `channels` = coils and the
/// uniform one: entry `(a k, b c)` is `sum_r conj(m_k) m_c exp(-2 pi i (b - a) r)` up to one factor.
/// `work` holds two vectors of `channels` planes.
pub fn map_gram<S: Ops>(
    s: &S,
    (channels, (h, w)): (usize, (usize, usize)),
    at: &[(isize, isize)],
    (maps, leads): (&S::Vector, usize),
    gram: &mut S::Wide,
) -> Result<()> {
    let n = channels * h * w;
    let (mut cross, mut tmp) = (s.vector(n)?, s.vector(n)?);
    let turn = |k: isize, n: usize| (k + (n / 2) as isize).rem_euclid(n as isize) as usize;
    let mut lags = Vec::with_capacity(at.len() * at.len());
    for a in at {
        lags.extend((at.iter()).map(|b| (turn(b.0 - a.0, h) * w + turn(b.1 - a.1, w)) as u32));
    }
    let lags = s.indices(&lags)?;
    for k in 0..channels {
        s.coil_products((channels - 1, k), (maps, leads), &mut cross)?;
        s.fft2c((h, w), false, &mut cross, &mut tmp)?;
        s.lag_gram((channels, k, at.len()), &lags, &cross, gram)?;
    }
    Ok(())
}
