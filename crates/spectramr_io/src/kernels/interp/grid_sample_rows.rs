//! The taps of [`super::grid_sample_2d`] and [`super::grid_sample_3d`]. A
//! point's taps ([`Taps2`], [`Taps3`]) hold its source indices, validity and weights, made with
//! the coordinate rule of the parent module and read for every channel (both parts of a complex one
//! through one walk). The driver is `grid_sample_run.rs`.

use super::{Axis, source_scalar};
use num_complex::Complex;

/// A tap that reads 0 (outside the image).
const OUT: usize = usize::MAX;

/// One 2-D output point: the `nw, ne, sw, se` source indices (or [`OUT`]) and weights, or `nan`
/// for a point whose source coordinate is not finite.
#[derive(Clone, Copy, Default)]
pub(super) struct Taps2 {
    i: [usize; 4],
    w: [f32; 4],
    nan: bool,
}

impl Taps2 {
    #[inline(always)]
    pub(super) fn new(ax: Axis, ay: Axis, w: usize, gx: f32, gy: f32) -> Self {
        let (x, y) = (ax.source(gx), ay.source(gy));
        let (xw, yn) = (x.floor(), y.floor());
        let (we, ns) = (x - xw, y - yn);
        // A non-finite source leaves a NaN fraction: torch returns NaN, here the canonical one.
        if we.is_nan() || ns.is_nan() {
            return Self {
                nan: true,
                ..Self::default()
            };
        }
        let (e, s) = (1.0 - we, 1.0 - ns);
        let (ix, iy) = (xw as i64, yn as i64);
        let at = |cx: Option<usize>, cy: Option<usize>| match (cx, cy) {
            (Some(cx), Some(cy)) => cy * w + cx,
            _ => OUT,
        };
        let (cw, ce, cn, cs) = (
            ax.at(ix),
            ax.at(ix.saturating_add(1)),
            ay.at(iy),
            ay.at(iy.saturating_add(1)),
        );
        Self {
            i: [at(cw, cn), at(ce, cn), at(cw, cs), at(ce, cs)],
            w: [s * e, s * we, ns * e, ns * we],
            nan: false,
        }
    }

    #[inline(always)]
    fn eval(&self, read: impl Fn(usize) -> f32) -> f32 {
        if self.nan {
            return f32::NAN;
        }
        let t = |k: usize| {
            if self.i[k] == OUT {
                0.0
            } else {
                read(self.i[k])
            }
        };
        let v = t(1).mul_add(self.w[1], t(0) * self.w[0]);
        t(3).mul_add(self.w[3], t(2).mul_add(self.w[2], v))
    }

    /// [`Taps2::eval`] of two parts at once.
    #[inline(always)]
    fn eval2(&self, read: impl Fn(usize) -> (f32, f32)) -> (f32, f32) {
        if self.nan {
            return (f32::NAN, f32::NAN);
        }
        let t = |k: usize| {
            if self.i[k] == OUT {
                (0.0, 0.0)
            } else {
                read(self.i[k])
            }
        };
        let (t0, t1, t2, t3) = (t(0), t(1), t(2), t(3));
        let w = &self.w;
        let a = t1.0.mul_add(w[1], t0.0 * w[0]);
        let b = t1.1.mul_add(w[1], t0.1 * w[0]);
        (
            t3.0.mul_add(w[3], t2.0.mul_add(w[2], a)),
            t3.1.mul_add(w[3], t2.1.mul_add(w[2], b)),
        )
    }
}

/// One 3-D output point: the corners inside the volume, in torch's order (x fastest, then y,
/// then z), with their source indices and weights; the first `n` entries are live. Packing them
/// here, once per point, keeps the bounds branch out of the per-channel loop.
#[derive(Clone, Copy, Default)]
pub(super) struct Taps3 {
    i: [usize; 8],
    w: [f32; 8],
    n: usize,
}

impl Taps3 {
    #[inline(always)]
    pub(super) fn new(axes: [Axis; 3], ac: bool, border: bool, p: &[f32; 3]) -> Self {
        let [ax, ay, az] = axes;
        let (w, h) = (ax.n, ay.n);
        let x = source_scalar(p[0], w, ac, border);
        let y = source_scalar(p[1], h, ac, border);
        let z = source_scalar(p[2], az.n, ac, border);
        let (x0, y0, z0) = (x.floor() as i64, y.floor() as i64, z.floor() as i64);
        let (fx0, fy0, fz0) = (x0 as f32, y0 as f32, z0 as f32);
        let (fx1, fy1, fz1) = ((x0 + 1) as f32, (y0 + 1) as f32, (z0 + 1) as f32);
        let (wx, ex) = (fx1 - x, x - fx0);
        let (ny, sy) = (fy1 - y, y - fy0);
        let (tz, bz) = (fz1 - z, z - fz0);
        let corners = [
            (x0, y0, z0, wx * ny * tz),
            (x0 + 1, y0, z0, ex * ny * tz),
            (x0, y0 + 1, z0, wx * sy * tz),
            (x0 + 1, y0 + 1, z0, ex * sy * tz),
            (x0, y0, z0 + 1, wx * ny * bz),
            (x0 + 1, y0, z0 + 1, ex * ny * bz),
            (x0, y0 + 1, z0 + 1, wx * sy * bz),
            (x0 + 1, y0 + 1, z0 + 1, ex * sy * bz),
        ];
        let mut t = Self::default();
        for (i, j, l, wt) in corners {
            if let (Some(i), Some(j), Some(l)) = (ax.at(i), ay.at(j), az.at(l)) {
                t.i[t.n] = (l * h + j) * w + i;
                t.w[t.n] = wt;
                t.n += 1;
            }
        }
        t
    }

    #[inline(always)]
    fn eval(&self, read: impl Fn(usize) -> f32) -> f32 {
        let mut acc = 0f32;
        for k in 0..self.n {
            acc += read(self.i[k]) * self.w[k];
        }
        acc
    }

    /// [`Taps3::eval`] of two parts at once (each part's sum in the same order).
    #[inline(always)]
    fn eval2(&self, read: impl Fn(usize) -> (f32, f32)) -> (f32, f32) {
        let (mut a, mut b) = (0f32, 0f32);
        for k in 0..self.n {
            let (x, y) = read(self.i[k]);
            a += x * self.w[k];
            b += y * self.w[k];
        }
        (a, b)
    }
}

/// A sampled element: float32, or complex64 sampled part by part with the same taps.
pub trait F32Parts: Copy + Default + Send + Sync {
    /// float32 parts per element: 1, or 2 for complex64.
    #[doc(hidden)]
    const PARTS: usize;
    #[doc(hidden)]
    fn gather(taps: &impl Gather, p: &[Self]) -> Self;
}

/// A point's taps read through `read` (the private [`Taps2`] / [`Taps3`]).
#[doc(hidden)]
pub trait Gather {
    fn value(&self, read: impl Fn(usize) -> f32) -> f32;
    /// Two parts read through one tap walk; each part as [`Gather::value`] computes it.
    #[inline(always)]
    fn value2(&self, read: impl Fn(usize) -> (f32, f32)) -> (f32, f32) {
        (self.value(|i| read(i).0), self.value(|i| read(i).1))
    }
}

impl Gather for Taps2 {
    #[inline(always)]
    fn value(&self, read: impl Fn(usize) -> f32) -> f32 {
        self.eval(read)
    }
    #[inline(always)]
    fn value2(&self, read: impl Fn(usize) -> (f32, f32)) -> (f32, f32) {
        self.eval2(read)
    }
}

impl Gather for Taps3 {
    #[inline(always)]
    fn value(&self, read: impl Fn(usize) -> f32) -> f32 {
        self.eval(read)
    }
    #[inline(always)]
    fn value2(&self, read: impl Fn(usize) -> (f32, f32)) -> (f32, f32) {
        self.eval2(read)
    }
}

impl F32Parts for f32 {
    const PARTS: usize = 1;
    #[inline(always)]
    fn gather(taps: &impl Gather, p: &[Self]) -> Self {
        crate::kernels::math::canon::canon(taps.value(|i| p[i]))
    }
}

impl F32Parts for Complex<f32> {
    const PARTS: usize = 2;
    #[inline(always)]
    fn gather(taps: &impl Gather, p: &[Self]) -> Self {
        let (re, im) = taps.value2(|i| (p[i].re, p[i].im));
        crate::kernels::math::canon::canon_c(Complex::new(re, im))
    }
}
