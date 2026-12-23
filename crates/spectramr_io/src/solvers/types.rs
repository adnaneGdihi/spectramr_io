//! The shapes, coefficients and scalar operations [`super::space::Space`] speaks.

use super::meta::named;
use crate::core::error::{Error, Result};
use num_complex::Complex;

pub type C32 = Complex<f32>;

/// The image grid of one call: `items` independent solves of `frames` coupled `(h, w)` planes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Grid {
    pub items: usize,
    pub frames: usize,
    pub h: usize,
    pub w: usize,
}

impl Grid {
    /// Elements of one plane.
    pub fn plane(&self) -> usize {
        self.h * self.w
    }

    /// Elements of one item's image vector.
    pub fn n(&self) -> usize {
        self.frames * self.plane()
    }
}

/// The leading `(items, frames)` of an array shared over some of the grid's planes: each is 1 or
/// the grid's.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Lead {
    pub items: usize,
    pub frames: usize,
}

impl Lead {
    /// One plane shared over every item and frame.
    pub const ONE: Lead = Lead {
        items: 1,
        frames: 1,
    };

    /// The array's plane for plane `frame` of `item`.
    pub fn at(&self, item: usize, frame: usize) -> usize {
        (item % self.items) * self.frames + frame % self.frames
    }
}

/// The coil dimension of a call: coil data is `(items, frames, coils, h, w)`, the image
/// `(items, frames, sets, h, w)` with one plane per map set (`sets = 1` but for soft SENSE).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Coils {
    pub grid: Grid,
    pub sets: usize,
    pub coils: usize,
    /// How the maps `(maps, sets, coils, h, w)` are shared.
    pub maps: Lead,
}

impl Coils {
    /// Elements of one item's coil data.
    pub fn data(&self) -> usize {
        self.coils * self.grid.n()
    }

    /// Elements of one item's image.
    pub fn image(&self) -> usize {
        self.sets * self.grid.n()
    }

    /// Elements of the maps.
    pub fn maps_len(&self) -> usize {
        self.maps.items * self.maps.frames * self.sets * self.coils * self.grid.plane()
    }
}

/// The data of a call: coil data as measured, or `b = A^H y` in its place, an image as
/// [`Operator::rhs`](super::ops::Operator::rhs) would give it, mask and weights applied. An
/// iteration needs `y` only through `b`, but only the measured data has a residual.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Given<T> {
    Kspace(T),
    Adjoint(T),
}

impl<T> From<T> for Given<T> {
    fn from(y: T) -> Self {
        Given::Kspace(y)
    }
}

impl<T> Given<T> {
    pub fn map<U>(self, f: impl FnOnce(T) -> U) -> Given<U> {
        match self {
            Given::Kspace(y) => Given::Kspace(f(y)),
            Given::Adjoint(b) => Given::Adjoint(f(b)),
        }
    }

    /// Whichever was given.
    pub fn any(self) -> T {
        match self {
            Given::Kspace(v) | Given::Adjoint(v) => v,
        }
    }

    /// The measured data. A row that does not list `Input::Adjoint` is never given anything else.
    pub fn kspace(self) -> Result<T> {
        match self {
            Given::Kspace(y) => Ok(y),
            Given::Adjoint(_) => Err(Error::Value(
                "this method reads k-space and was given A^H y".into(),
            )),
        }
    }
}

/// `k * s[item]`, or `k` for every item.
pub struct Coef<'a, S> {
    pub k: f64,
    pub s: Option<&'a S>,
}

impl<S> Clone for Coef<'_, S> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<S> Copy for Coef<'_, S> {}

/// The constant `k`.
pub fn num<'a, S>(k: f64) -> Coef<'a, S> {
    Coef { k, s: None }
}

/// The scalar of each item.
pub fn per<S>(s: &S) -> Coef<'_, S> {
    Coef { k: 1.0, s: Some(s) }
}

/// Minus the scalar of each item.
pub fn neg<S>(s: &S) -> Coef<'_, S> {
    Coef {
        k: -1.0,
        s: Some(s),
    }
}

/// A per-item scalar operation `f(a, b)` of [`Space::map`]. `vec.cu` holds the same table by
/// number; append, never renumber.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum Op {
    Add = 0,
    Sub = 1,
    Mul = 2,
    /// `a / b`, 0 when `b` is not positive or the quotient is not finite: the step of an item
    /// whose search direction vanished.
    Div = 3,
    Max = 4,
    Min = 5,
    /// `sqrt(a)`; `b` unread.
    Sqrt = 6,
    /// 1 when `a > b`, else 0 (also for NaN).
    Gt = 7,
    /// `a` when `b` is nonzero, else 0, whatever `a` is.
    Gate = 8,
    /// `a` when `b` is nonzero, else 1.
    GateOne = 9,
    /// Nesterov's `(1 + sqrt(1 + 4 a^2)) / 2`; `b` unread.
    NextT = 10,
    /// `(a - 1) / b`.
    Momentum = 11,
    /// `a` when it is nonzero, else `b`: the first event an item meets is the one it keeps.
    First = 12,
    /// 1 when `a` is 0, else 0.
    IsZero = 13,
    /// The [`Status`] of a test `a <= b`: `CONVERGED`, `NONFINITE` or 0.
    Within = 14,
    /// The [`Status`] of a curvature `a` met with a residual `b`: 0 when `a` is finite and
    /// positive, else `NONFINITE`, `CONVERGED` (no residual is left) or `BREAKDOWN`.
    Curvature = 15,
    /// [`Op::Curvature`] without `CONVERGED`: 0 as well when no residual is left.
    Broken = 16,
    /// 1 when the status `a` is `CONVERGED` and `b` is 0, else 0.
    Claim = 17,
    /// `a b^(1/32)`, for `b >= 0`.
    Root32 = 18,
    /// `a^b`, for `a >= 0`.
    Pow = 19,
}

/// The [`Status`] codes, their names and their macros in the kernels, handed to `$then`.
macro_rules! statuses {
    ($then:ident) => {
        $then! {
            MaxIter 0 "max_iter" "SV_MAX_ITER",
            Converged 1 "converged" "SV_CONVERGED",
            Breakdown 2 "breakdown" "SV_BREAKDOWN",
            NonFinite 3 "nonfinite" "SV_NONFINITE",
            // The data or the operator of the item is 0: there was nothing to solve.
            NoSignal 4 "no_signal" "SV_NO_SIGNAL",
            // The change between two iterates kept rising: the iteration leaves the solution.
            Diverged 5 "diverged" "SV_DIVERGED",
        }
    };
}
#[cfg(feature = "cuda")]
pub(crate) use statuses;

macro_rules! declare {
    ($($v:ident $code:literal $name:literal $cu:literal,)*) => {
        named!(
            /// What ended an item's solve; its code is its place, stored as float64.
            Status { $($v = $name),* }
        );
        $(const _: () = assert!(Status::$v as u8 == $code);)*
    };
}
statuses!(declare);

impl Status {
    pub const fn code(self) -> f64 {
        self as u8 as f64
    }
}

/// [`Status::code`] by name, where a float64 is wanted.
pub mod status {
    use super::Status;

    pub const MAX_ITER: f64 = Status::MaxIter.code();
    pub const CONVERGED: f64 = Status::Converged.code();
    pub const BREAKDOWN: f64 = Status::Breakdown.code();
    pub const NONFINITE: f64 = Status::NonFinite.code();
    pub const NO_SIGNAL: f64 = Status::NoSignal.code();
    pub const DIVERGED: f64 = Status::Diverged.code();
}

impl Op {
    pub fn apply(self, a: f64, b: f64) -> f64 {
        match self {
            Op::Add => a + b,
            Op::Sub => a - b,
            Op::Mul => a * b,
            Op::Div => {
                let q = a / b;
                if b > 0.0 && q.is_finite() { q } else { 0.0 }
            }
            Op::Max => {
                if a > b {
                    a
                } else {
                    b
                }
            }
            Op::Min => {
                if a < b {
                    a
                } else {
                    b
                }
            }
            Op::Sqrt => a.sqrt(),
            Op::Gt => f64::from(u8::from(a > b)),
            Op::Gate => {
                if b != 0.0 {
                    a
                } else {
                    0.0
                }
            }
            Op::GateOne => {
                if b != 0.0 {
                    a
                } else {
                    1.0
                }
            }
            Op::NextT => (1.0 + (1.0 + 4.0 * a * a).sqrt()) / 2.0,
            Op::Momentum => (a - 1.0) / b,
            Op::First => {
                if a != 0.0 {
                    a
                } else {
                    b
                }
            }
            Op::IsZero => f64::from(u8::from(a == 0.0)),
            Op::Within if !a.is_finite() => status::NONFINITE,
            Op::Within if a <= b => status::CONVERGED,
            Op::Within => status::MAX_ITER,
            Op::Curvature if !a.is_finite() || !b.is_finite() => status::NONFINITE,
            Op::Curvature if a > 0.0 => status::MAX_ITER,
            Op::Curvature if b > 0.0 => status::BREAKDOWN,
            Op::Curvature => status::CONVERGED,
            Op::Broken if !a.is_finite() || !b.is_finite() => status::NONFINITE,
            Op::Broken if a > 0.0 || b <= 0.0 => status::MAX_ITER,
            Op::Broken => status::BREAKDOWN,
            Op::Root32 => a * b.sqrt().sqrt().sqrt().sqrt().sqrt(),
            Op::Pow => a.powf(b),
            Op::Claim => f64::from(u8::from(a == status::CONVERGED && b == 0.0)),
        }
    }
}

/// A per-item reduction over a vector's magnitudes ([`Space::measure`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum Norm {
    /// `sum |x|`.
    One = 0,
    /// `max |x|`.
    Peak = 1,
}

/// The top-left `(rows, cols)` block of every plane that a threshold leaves alone (a wavelet's
/// coarse band); `(0, 0)` exempts nothing.
pub type Corner = (usize, usize);
