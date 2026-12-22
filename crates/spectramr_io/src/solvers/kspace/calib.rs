//! The calibration shared by the k-space methods. A calibration window is one vector `v` of
//! `u = wh ww C` samples, tap-major and coil-minor, and the block gives one Gram matrix
//! `G = A^H A`, `A` holding one window per row. A kernel is then a principal submatrix of `G`
//! solved against its target columns, with the ridge `lam ||G_P||_F / n_P`, so no method forms
//! its own `A`.

use super::geometry::Block;
use crate::solvers::space::Space;
use std::ops::Range;

/// One calibration: `coils` channels of `(h, w)` planes, a `(wh, ww)` window and the block.
#[derive(Clone, Copy, Debug)]
pub struct Calib {
    pub coils: usize,
    pub plane: (usize, usize),
    pub window: (usize, usize),
    pub block: Block,
}

impl Calib {
    /// Columns of `A`.
    pub fn unknowns(&self) -> usize {
        self.window.0 * self.window.1 * self.coils
    }

    /// Rows of `A`.
    pub fn equations(&self) -> usize {
        self.block.windows(self.window)
    }

    /// The column of coil `c` at tap `t`.
    pub fn column(&self, t: usize, c: usize) -> u32 {
        (t * self.coils + c) as u32
    }

    /// The tap at the window's centre.
    pub fn centre(&self) -> usize {
        self.window.0 * self.window.1 / 2
    }

    /// The flat offset in a plane of the first sample of row `r` of `A`.
    pub fn origin(&self, r: usize) -> usize {
        let across = self.block.width - self.window.1 + 1;
        (self.block.top + r / across) * self.plane.1 + self.block.left + r % across
    }

    /// The flat offset of tap `t` from the window's first sample.
    pub fn offset(&self, t: usize) -> usize {
        t / self.window.1 * self.plane.1 + t % self.window.1
    }
}

/// Ridge systems over the columns of one [`Calib`]: system `s` has the source columns
/// `sources[start[s]..start[s + 1]]` and the `nt` targets `targets[s nt..]`. Its weights are
/// `(nt, n_s)` at `start[s] nt`: the matrix that multiplies the sources.
#[derive(Clone, Debug)]
pub struct Systems {
    pub nt: usize,
    pub start: Vec<u32>,
    pub sources: Vec<u32>,
    pub targets: Vec<u32>,
}

impl Systems {
    pub fn new(nt: usize) -> Self {
        Systems {
            nt,
            start: vec![0],
            sources: Vec::new(),
            targets: Vec::new(),
        }
    }

    pub fn push(&mut self, sources: impl Iterator<Item = u32>, targets: impl Iterator<Item = u32>) {
        self.sources.extend(sources);
        self.targets.extend(targets);
        self.start.push(self.sources.len() as u32);
    }

    pub fn count(&self) -> usize {
        self.start.len() - 1
    }

    pub fn size(&self, s: usize) -> usize {
        (self.start[s + 1] - self.start[s]) as usize
    }

    /// The largest number of unknowns of a system.
    pub fn largest(&self) -> usize {
        (0..self.count()).map(|s| self.size(s)).max().unwrap_or(0)
    }

    /// Weights of one item.
    pub fn weights(&self) -> usize {
        self.sources.len() * self.nt
    }
}

/// The index arrays of [`Systems`] on a backend.
pub struct Uploaded<I> {
    pub start: I,
    pub sources: I,
    pub targets: I,
}

/// What this lane needs from a backend beyond [`Space`]. `items` is the range of items one
/// sampling mask covers; every buffer is indexed by the absolute item.
pub trait Ops: Space {
    /// Read-only u32.
    type Indices;
    /// Complex128.
    type Wide;

    fn indices(&self, values: &[u32]) -> crate::core::error::Result<Self::Indices>;
    /// `n` complex128 per item.
    fn wide(&self, n: usize) -> crate::core::error::Result<Self::Wide>;
    /// The scratch of [`Ops::ridge_solve`].
    fn solve_scratch(&self, sys: &Systems) -> crate::core::error::Result<Self::Wide>;
    /// The scratch of [`Ops::calib_gram`].
    fn gram_scratch(&self, c: &Calib) -> crate::core::error::Result<Self::Wide>;
    /// `gram[item] = A^H A`, `(u, u)`, from the calibration block of the coil data `y`.
    fn calib_gram(
        &self,
        c: &Calib,
        items: Range<usize>,
        y: &Self::Vector,
        scratch: &mut Self::Wide,
        gram: &mut Self::Wide,
    ) -> crate::core::error::Result<()>;
    /// Every system of `sys` for every item of `items`, into `weights` (`sys.weights()` per item).
    /// A system that is not positive definite leaves NaN weights.
    fn ridge_solve(
        &self,
        sys: (&Systems, &Uploaded<Self::Indices>),
        unknowns_lam: (usize, f64),
        items: Range<usize>,
        gram: &Self::Wide,
        scratch: &mut Self::Wide,
        weights: &mut Self::Vector,
    ) -> crate::core::error::Result<()>;
    /// The scratch of [`Ops::interpolate`] for at most `samples` source values and results.
    fn apply_scratch(&self, samples: usize) -> crate::core::error::Result<Self::Vector>;
    /// At every point of `points`, `out[c] = sum_k W[c, k] y[c_k, point + offset_t]`, `k` running
    /// over the taps `t` and coils `c_k`; `W` is `(coils, taps coils)` at `at` of the item's
    /// weights. `offsets` are the taps' flat offsets as two's complement. One dense product per
    /// item and pattern.
    #[allow(clippy::too_many_arguments)]
    fn interpolate(
        &self,
        coils_hw: (usize, usize),
        offsets_taps: (&Self::Indices, usize),
        points_count: (&Self::Indices, usize),
        weights_at: (&Self::Vector, usize),
        items: Range<usize>,
        y: &Self::Vector,
        scratch: &mut Self::Vector,
        out: &mut Self::Vector,
    ) -> crate::core::error::Result<()>;
    /// The image-space kernels of one kernel per coil: `kernels[item][source][target][pos_t] =
    /// W_target[t, source]`, less 1 at `centre` for `source = target`; zero elsewhere.
    /// `positions` holds one flat position per tap.
    #[allow(clippy::too_many_arguments)]
    fn scatter(
        &self,
        sys: (&Systems, &Uploaded<Self::Indices>),
        coils_hw_centre: (usize, usize, usize),
        positions: &Self::Indices,
        items: Range<usize>,
        weights: &Self::Vector,
        kernels: &mut Self::Vector,
    ) -> crate::core::error::Result<()>;
}

/// The index arrays of `sys` uploaded.
pub fn upload<S: Ops>(s: &S, sys: &Systems) -> crate::core::error::Result<Uploaded<S::Indices>> {
    Ok(Uploaded {
        start: s.indices(&sys.start)?,
        sources: s.indices(&sys.sources)?,
        targets: s.indices(&sys.targets)?,
    })
}
