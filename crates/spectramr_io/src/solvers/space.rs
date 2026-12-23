//! The vector backend every solver is written against, and the shapes it speaks.
//!
//! A vector is complex64 `(items, n)`, contiguous. An **item** is solved on its own: every
//! reduction, step and stopping decision is one float64 [`Space::Scalars`] entry per item, so an
//! item's result does not depend on its batch neighbours. What an item holds is the method's
//! business: an image vector is `(frames, H, W)` ([`Grid`]) and coil data `(frames, C, H, W)`. A
//! per-image method runs with `frames = 1` and every leading dim an item; a method that couples a
//! time, contrast or map-set dim puts it in `frames`, and nothing in this trait changes.
//!
//! Memory: a buffer is taken from the space during a method's setup and lives until the solve
//! ends. The CUDA space runs a method twice: once *measuring*, where every operation returns at
//! once and only the buffer sizes are added up, then for real over the one workspace of that size.
//! So a method allocates before its loop, never inside it, and never on a value it computed.
//!
//! Nothing here reads a value on the host except [`Space::read`].

pub use super::types::*;
use crate::core::error::{Error, Result};
use crate::kernels::wavelet::Bank;

/// One backend. Vector lengths are checked by the caller's [`Grid`]; a mismatch is an error, not
/// a panic. Every method of an output `&mut` vector writes all of it unless it says otherwise.
pub trait Space {
    /// Complex64 `(items, n)`.
    type Vector;
    /// Float64 `(items,)`. Written through a shared reference, so an update may name its own input.
    type Scalars;
    /// Read-only float32: a mask, weights or filter taps.
    type Weights;

    /// Whether [`Space::read`] costs nothing, so a loop may leave early by default.
    const HOST: bool;

    fn items(&self) -> usize;

    // ---- memory, in a method's setup only ----

    /// A zeroed vector of `n` elements per item.
    fn vector(&self, n: usize) -> Result<Self::Vector>;
    /// Scalars holding `v` for every item.
    fn scalars(&self, v: f64) -> Result<Self::Scalars>;
    /// `values`, one per item, into `s`.
    fn fill_scalars(&self, s: &Self::Scalars, values: &[f64]) -> Result<()>;
    /// `values` as backend weights.
    fn weights(&self, values: &[f32]) -> Result<Self::Weights>;

    // ---- vectors ----

    fn zero(&self, x: &mut Self::Vector) -> Result<()>;
    fn copy(&self, x: &Self::Vector, y: &mut Self::Vector) -> Result<()>;
    /// `y = a x + b y`; an item with `a = 0, b = 1` is left untouched, bit for bit.
    fn axpby(
        &self,
        a: Coef<Self::Scalars>,
        x: &Self::Vector,
        b: Coef<Self::Scalars>,
        y: &mut Self::Vector,
    ) -> Result<()>;
    /// `y = a x + b z` in one pass: the bits of a copy of `z` and [`Space::axpby`].
    fn axpbz(
        &self,
        a: Coef<Self::Scalars>,
        x: &Self::Vector,
        b: Coef<Self::Scalars>,
        z: &Self::Vector,
        y: &mut Self::Vector,
    ) -> Result<()>;
    /// `x = a x`; an item with `a = 1` is left untouched.
    fn scale(&self, a: Coef<Self::Scalars>, x: &mut Self::Vector) -> Result<()>;
    /// `out = new + m (new - old)`.
    fn extrapolate(
        &self,
        new: &Self::Vector,
        old: &Self::Vector,
        m: Coef<Self::Scalars>,
        out: &mut Self::Vector,
    ) -> Result<()>;
    /// `x = old` for every item whose `active` is 0: how a loop freezes a converged item.
    /// `x = 0` for the items whose `keep` is 0, whatever they hold.
    fn blank(&self, keep: &Self::Scalars, x: &mut Self::Vector) -> Result<()>;
    fn hold(&self, active: &Self::Scalars, old: &Self::Vector, x: &mut Self::Vector) -> Result<()>;
    /// `x = S_t(x)`, the complex soft threshold `max(0, 1 - t / |x|) x`, outside `corner` of every
    /// `(h, w)` plane.
    fn soft(
        &self,
        t: Coef<Self::Scalars>,
        plane: (usize, usize),
        corner: Corner,
        x: &mut Self::Vector,
    ) -> Result<()>;
    /// `x = x / max(1, |x| / r)`, the projection on the complex disc of radius `r`, outside
    /// `corner`, where it is 0: the dual prox of what [`Space::soft`] is the prox of.
    fn clip(
        &self,
        r: Coef<Self::Scalars>,
        plane: (usize, usize),
        corner: Corner,
        x: &mut Self::Vector,
    ) -> Result<()>;
    /// The same standard complex normal draw, a function of `seed` and `n` alone, in every item.
    fn noise(&self, seed: u64, x: &mut Self::Vector) -> Result<()>;

    // ---- reductions, accumulated in float64 in an order that never changes ----

    /// `out = Re <x, y>`.
    fn dot(&self, x: &Self::Vector, y: &Self::Vector, out: &Self::Scalars) -> Result<()>;
    /// `out = Re <a - b, c - d>` in one pass.
    fn dot_diff(
        &self,
        ab: (&Self::Vector, &Self::Vector),
        cd: (&Self::Vector, &Self::Vector),
        out: &Self::Scalars,
    ) -> Result<()>;
    /// `out = norm |x|` outside `corner` of every `(h, w)` plane.
    fn measure(
        &self,
        norm: Norm,
        plane: (usize, usize),
        corner: Corner,
        x: &Self::Vector,
        out: &Self::Scalars,
    ) -> Result<()>;

    /// `v = z - step (v - b)`, the gradient step of a proximal method from `v = A^H A z`.
    fn relax(
        &self,
        step: &Self::Scalars,
        z: &Self::Vector,
        b: &Self::Vector,
        v: &mut Self::Vector,
    ) -> Result<()> {
        self.axpby(num(-1.0), b, num(1.0), v)?;
        self.axpby(num(1.0), z, neg(step), v)
    }

    // ---- scalars ----

    /// `out = op(a, b)` per item; `out` may be a scalar of `a` or `b`.
    fn map(
        &self,
        op: Op,
        a: Coef<Self::Scalars>,
        b: Coef<Self::Scalars>,
        out: &Self::Scalars,
    ) -> Result<()>;
    /// The scalars on the host: a sync on CUDA, so only for an early exit the caller asked for.
    /// `None` while measuring, where the caller goes on as if nothing had converged.
    fn read(&self, s: &Self::Scalars) -> Result<Option<Vec<f64>>>;

    // ---- MRI ----

    /// The centred orthonormal 2-D DFT (`fft2c`, `ifft2c` when `inverse`) of every `(h, w)` plane
    /// of `x`, in place; `tmp` has at least `x`'s length, and only that many of its first elements
    /// are overwritten or left alone. A shorter `tmp` is refused on every backend.
    fn fft2c(
        &self,
        plane: (usize, usize),
        inverse: bool,
        x: &mut Self::Vector,
        tmp: &mut Self::Vector,
    ) -> Result<()>;
    /// `y = F^H w F y` on every plane of the coil data `y`, `F = fft2c`. The centring shifts
    /// cancel, so `w` is read in the DFT's order: it must come from [`Space::dft_order`].
    fn filter(&self, c: &Coils, w: (&Self::Weights, Lead), y: &mut Self::Vector) -> Result<()>;
    /// `out = S^H F^H w F S x` with the weights of [`Space::dft_order`] and `S = 1` without maps;
    /// the coil data `y` is overwritten or left alone. A backend fuses it where it can.
    fn gram(
        &self,
        c: &Coils,
        maps: Option<&Self::Vector>,
        w: (&Self::Weights, Lead),
        x: &Self::Vector,
        (y, out): (&mut Self::Vector, &mut Self::Vector),
    ) -> Result<()> {
        apart(self, c, maps, w, x, (y, out))
    }
    /// The centred weights `(lead, h, w)`, squared when `square`, in the DFT's own order for
    /// [`Space::filter`]. Setup only: it takes a buffer.
    fn dft_order(
        &self,
        w: (&Self::Weights, Lead),
        plane: (usize, usize),
        square: bool,
    ) -> Result<Self::Weights>;
    /// `y *= w` on every coil of the coil data `y`.
    fn weigh(&self, c: &Coils, w: (&Self::Weights, Lead), y: &mut Self::Vector) -> Result<()>;
    /// `y_c = sum_m S_{m,c} x_m`.
    fn expand(
        &self,
        c: &Coils,
        maps: &Self::Vector,
        x: &Self::Vector,
        y: &mut Self::Vector,
    ) -> Result<()>;
    /// `out = d v` element by element, `d` and `v` one image per item and frame of `g`.
    fn times(
        &self,
        g: Grid,
        d: &Self::Vector,
        v: &Self::Vector,
        out: &mut Self::Vector,
    ) -> Result<()> {
        let maps = Lead {
            items: g.items,
            frames: g.frames,
        };
        let one = Coils {
            grid: g,
            sets: 1,
            coils: 1,
            maps,
        };
        self.expand(&one, d, v, out)
    }
    /// `x_m = sum_c conj(S_{m,c}) y_c`.
    fn combine(
        &self,
        c: &Coils,
        maps: &Self::Vector,
        y: &Self::Vector,
        x: &mut Self::Vector,
    ) -> Result<()>;
    /// `out = ||S||^2`, the largest eigenvalue of `S(r)^H S(r)` over the item's pixels `r`; over two
    /// map sets its trace, which is no smaller.
    fn map_power(&self, c: &Coils, maps: &Self::Vector, out: &Self::Scalars) -> Result<()>;
    /// `out = max |w|` over the planes of each item.
    fn weight_peak(
        &self,
        w: (&Self::Weights, Lead),
        plane: (usize, usize),
        out: &Self::Scalars,
    ) -> Result<()>;
    /// `x = Psi x`, or `Psi^H x`, on every plane: [`crate::kernels::wavelet`], whose `taps` are
    /// `bank.taps()` as weights. `tmp` has `x`'s length and is overwritten.
    fn wavelet(
        &self,
        bank: &Bank,
        taps: &Self::Weights,
        plane: (usize, usize),
        inverse: bool,
        x: &mut Self::Vector,
        tmp: &mut Self::Vector,
    ) -> Result<()>;
}

/// Refuses a scratch of `len` elements where `need` are used.
pub fn scratch_holds(len: usize, need: usize) -> Result<()> {
    if len < need {
        return Err(Error::Value(format!(
            "fft2c scratch: {len} elements for {need}"
        )));
    }
    Ok(())
}

/// [`Space::gram`] by the operations it is made of.
pub fn apart<S: Space + ?Sized>(
    s: &S,
    c: &Coils,
    maps: Option<&S::Vector>,
    w: (&S::Weights, Lead),
    x: &S::Vector,
    (y, out): (&mut S::Vector, &mut S::Vector),
) -> Result<()> {
    match maps {
        Some(m) => {
            s.expand(c, m, x, y)?;
            s.filter(c, w, y)?;
            s.combine(c, m, y, out)
        }
        None => {
            s.copy(x, out)?;
            s.filter(c, w, out)
        }
    }
}
