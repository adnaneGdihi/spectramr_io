//! One unit's transform, planned once on the calling thread (where the planner caches the
//! lengths) and run by any thread with its own [`Scratch`]: the owner of the per-unit passes for
//! [`super::transform_threads`] and for callers that fuse work between a forward and an inverse
//! transform of each unit.

use super::super::math::Real;
use super::pass::{self, Axis, tile_width};
use super::plan::FftReal;
use super::{Conv, Dir};
use num_complex::Complex;
use rustfft::FftDirection;

/// The passes over a C-contiguous unit of `shape`, transforming `axes` (strictly increasing).
pub struct UnitPlan<T: FftReal> {
    pub(super) axes: Vec<Axis<T>>,
    pub(super) scale: Option<T>,
    len: usize,
    tile_len: usize,
    fft_len: usize,
}

/// One thread's tile and rustfft scratch for a [`UnitPlan`].
pub struct Scratch<T> {
    tile: Vec<Complex<T>>,
    fs: Vec<Complex<T>>,
}

impl<T: FftReal> UnitPlan<T> {
    pub fn new(shape: &[usize], axes: &[usize], dir: Dir, conv: Conv) -> Self {
        let fdir = match dir {
            Dir::Forward => FftDirection::Forward,
            Dir::Inverse => FftDirection::Inverse,
        };
        // Last array axis first, so the copy from `src` fuses with the contiguous row pass.
        let plan: Vec<Axis<T>> = axes
            .iter()
            .rev()
            .map(|&a| {
                let n = shape[a];
                let (h, back) = (n / 2, (n - n / 2) % n);
                let (pre, post) = match (conv, dir) {
                    (Conv::Centred, _) => (back, h),
                    (Conv::TorchIo, Dir::Forward) => (0, h),
                    (Conv::TorchIo, Dir::Inverse) => (back, 0),
                    (Conv::Plain, _) => (0, 0),
                };
                Axis {
                    n,
                    outer: shape[..a].iter().product(),
                    inner: shape[a + 1..].iter().product(),
                    pre,
                    post,
                    fft: T::plan(n, fdir),
                }
            })
            .collect();
        let big_n: f64 = axes.iter().map(|&a| shape[a] as f64).product();
        let scale = match (conv, dir) {
            (Conv::Centred, _) => Some(<T as Real>::from_f64(1.0 / big_n.sqrt())),
            (Conv::TorchIo, Dir::Forward) => None,
            (Conv::TorchIo | Conv::Plain, Dir::Inverse) => Some(<T as Real>::from_f64(1.0 / big_n)),
            (Conv::Plain, Dir::Forward) => None,
        };
        let tile_len = plan
            .iter()
            .filter(|ax| ax.inner > 1)
            .map(|ax| tile_width::<T>(ax.n, ax.inner) * ax.n)
            .max()
            .unwrap_or(0);
        let fft_len = plan
            .iter()
            .map(|ax| ax.fft.get_inplace_scratch_len())
            .max()
            .unwrap_or(0);
        Self {
            axes: plan,
            scale,
            len: shape.iter().product(),
            tile_len,
            fft_len,
        }
    }

    /// Elements of one unit.
    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    pub fn scratch(&self) -> Scratch<T> {
        let zero = Complex::new(T::ZERO, T::ZERO);
        Scratch {
            tile: vec![zero; self.tile_len],
            fs: vec![zero; self.fft_len],
        }
    }

    /// The transform of one unit into `buf`, read from `src` when given, else in place.
    pub fn run(&self, src: Option<&[Complex<T>]>, buf: &mut [Complex<T>], s: &mut Scratch<T>) {
        pass::unit(&self.axes, src, buf, self.scale, &mut s.tile, &mut s.fs);
    }
}
