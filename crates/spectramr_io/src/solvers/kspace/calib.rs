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

    /// Entries of `A`: what the Gram scratch holds per item and `calib_gram` writes.
    pub fn entries(&self) -> usize {
        self.unknowns() * self.equations()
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
    /// The scratch of [`Ops::ridge_solve`] for any of `sys`.
    fn solve_scratch(&self, sys: &[Systems]) -> crate::core::error::Result<Self::Wide>;
    /// The scratch of [`Ops::calib_gram`] for any of `c`.
    fn gram_scratch(&self, c: &[Calib]) -> crate::core::error::Result<Self::Wide>;
    /// `gram[item] = A^H A`, `(u, u)`, from the calibration block of the coil data `y`.
    fn calib_gram(
        &self,
        c: &Calib,
        items: Range<usize>,
        y: &Self::Vector,
        scratch: &mut Self::Wide,
        gram: &mut Self::Wide,
    ) -> crate::core::error::Result<()>;
    /// Copies the first `n` elements of `x`, those of item 0, to every item of `n` elements.
    fn share_wide(&self, n: usize, x: &mut Self::Wide) -> crate::core::error::Result<()>;
    /// `x` on the host: a sync on CUDA, so for setup only. `None` while measuring.
    fn read_wide(
        &self,
        x: &Self::Wide,
    ) -> crate::core::error::Result<Option<Vec<crate::kernels::linalg::C64>>>;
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
    /// At every point of `points`, `out[o] = sum_k W[o, k] y[c_k, point + offset_t]`, `k` running
    /// over the taps `t` and coils `c_k`, for `outputs` planes `o` of the grid `y` is on (`coils`
    /// of them for GRAPPA); `W` is `(outputs, taps coils)` at `at` of the item's
    /// weights. `offsets` are the taps' flat offsets as two's complement. Result `q` goes to
    /// `places[q]` of the planes of `out`, of `place_hw` elements. One dense product per item and
    /// pattern.
    #[allow(clippy::too_many_arguments)]
    fn interpolate(
        &self,
        coils_hw_outputs: (usize, usize, usize),
        offsets_taps: (&Self::Indices, usize),
        points_count: (&Self::Indices, usize),
        places_hw: (&Self::Indices, usize),
        weights_at: (&Self::Vector, usize),
        items: Range<usize>,
        y: &Self::Vector,
        scratch: &mut Self::Vector,
        out: &mut Self::Vector,
    ) -> crate::core::error::Result<()>;
    /// [`Ops::interpolate`] for many patterns at once: point `q` of `points` is filled with the
    /// weights of system `pattern[q]` of `sys` (`nt` = coils). `offsets` are the flat offsets of
    /// every tap of the window.
    #[allow(clippy::too_many_arguments)]
    fn interpolate_points(
        &self,
        coils_hw: (usize, usize),
        sys: (&Systems, &Uploaded<Self::Indices>),
        offsets: &Self::Indices,
        points_pattern: (&Self::Indices, &Self::Indices, usize),
        items: Range<usize>,
        y: &Self::Vector,
        weights: &Self::Vector,
        out: &mut Self::Vector,
    ) -> crate::core::error::Result<()>;
    /// `out[item]`: the 95th percentile over the object of the g-factor of the interpolation
    /// `weights` of `sys`, on a grid of at most 32 x 32 pixels, the coil combination taken from
    /// the central samples of the block. NaN stays where the data or the weights give none.
    /// `probe` holds `32 * 32 * (coils + 1)` per item.
    #[allow(clippy::too_many_arguments)]
    fn amplification(
        &self,
        c: &Calib,
        sys: (&Systems, &Uploaded<Self::Indices>),
        items: Range<usize>,
        y: &Self::Vector,
        weights: &Self::Vector,
        probe: &mut Self::Wide,
        out: &Self::Scalars,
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

/// The pixel grid and the central `(top, left, height, width)` of the block that
/// [`Ops::amplification`] uses, at most `cap` each way.
pub fn probe(c: &Calib, cap: usize) -> ((usize, usize), (usize, usize, usize, usize)) {
    let (h, w) = c.plane;
    let cut = |from: usize, len: usize, centre: usize| {
        let lo = from.max(centre.saturating_sub(cap / 2));
        (lo, (from + len).min(centre + cap.div_ceil(2)) - lo)
    };
    let (top, height) = cut(c.block.top, c.block.height, h / 2);
    let (left, width) = cut(c.block.left, c.block.width, w / 2);
    ((h.min(cap), w.min(cap)), (top, left, height, width))
}

/// The index arrays of `sys` uploaded.
pub fn upload<S: Ops>(s: &S, sys: &Systems) -> crate::core::error::Result<Uploaded<S::Indices>> {
    Ok(Uploaded {
        start: s.indices(&sys.start)?,
        sources: s.indices(&sys.sources)?,
        targets: s.indices(&sys.targets)?,
    })
}
