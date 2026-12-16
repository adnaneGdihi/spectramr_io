//! The taps and the row driver of [`super::grid_sample_2d`] and [`super::grid_sample_3d`]. A
//! point's taps ([`Taps2`], [`Taps3`]) hold its source indices, validity and weights, made with
//! the coordinate rule of the parent module. Per sample, the
//! output rows are cut into one block per thread; each row's taps are made once into a per-thread
//! row buffer and then read for every channel, so the coordinate work is once per point instead of
//! once per channel (or twice for a complex channel sampled as two real parts). Each point's value
//! depends on its grid point and its source plane only, so the result does not depend on the
//! thread count. Both loops are built for FMA hardware too, where `mul_add` is one instruction
//! (the same fused value either way).

use super::super::super::super::core::scoped_par::{threads_for, try_for_each_run};
use super::{Axis, source_scalar};
use multiversion::multiversion;
use num_complex::Complex;
use std::convert::Infallible;

/// A tap that reads 0 (outside the image).
const OUT: usize = usize::MAX;

/// One 2-D output point: the `nw, ne, sw, se` source indices (or [`OUT`]) and weights, or the
/// NaN of a point whose source coordinate is not finite.
#[derive(Clone, Copy, Default)]
pub(super) struct Taps2 {
    i: [usize; 4],
    w: [f32; 4],
    nan: Option<f32>,
}

impl Taps2 {
    #[inline(always)]
    fn new(ax: Axis, ay: Axis, w: usize, gx: f32, gy: f32) -> Self {
        let (x, y) = (ax.source(gx), ay.source(gy));
        let (xw, yn) = (x.floor(), y.floor());
        let (we, ns) = (x - xw, y - yn);
        // A non-finite source leaves a NaN fraction, as torch's; `gather` writes it canonical.
        if we.is_nan() || ns.is_nan() {
            return Self {
                nan: Some(if we.is_nan() { we } else { ns }),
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
            nan: None,
        }
    }

    #[inline(always)]
    fn eval(&self, read: impl Fn(usize) -> f32) -> f32 {
        if let Some(v) = self.nan {
            return v;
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
        if let Some(v) = self.nan {
            return (v, v);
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
    fn new(axes: [Axis; 3], ac: bool, border: bool, p: &[f32; 3]) -> Self {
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
    #[inline(always)]
    fn gather(taps: &impl Gather, p: &[Self]) -> Self {
        crate::kernels::math::canon::canon(taps.value(|i| p[i]))
    }
}

impl F32Parts for Complex<f32> {
    #[inline(always)]
    fn gather(taps: &impl Gather, p: &[Self]) -> Self {
        let (re, im) = taps.value2(|i| (p[i].re, p[i].im));
        crate::kernels::math::canon::canon_c(Complex::new(re, im))
    }
}

/// How a row of grid points becomes taps.
pub(super) trait Plan: Sync {
    type Tap: Gather + Copy + Default + Send;
    /// Grid components per point.
    const K: usize;
    fn fill(&self, g: &[f32], taps: &mut [Self::Tap]);
}

pub(super) struct Bilinear {
    pub ax: Axis,
    pub ay: Axis,
    pub w: usize,
}

pub(super) struct Trilinear {
    pub axes: [Axis; 3],
    pub ac: bool,
    pub border: bool,
}

#[multiversion(targets("x86_64+avx512f+avx512vl", "x86_64+avx2+fma"))]
fn fill2(ax: Axis, ay: Axis, w: usize, g: &[f32], taps: &mut [Taps2]) {
    for (t, xy) in taps.iter_mut().zip(g.as_chunks::<2>().0) {
        *t = Taps2::new(ax, ay, w, xy[0], xy[1]);
    }
}

#[multiversion(targets("x86_64+avx512f+avx512vl", "x86_64+avx2+fma"))]
fn fill3(axes: [Axis; 3], ac: bool, border: bool, g: &[f32], taps: &mut [Taps3]) {
    for (t, p) in taps.iter_mut().zip(g.as_chunks::<3>().0) {
        *t = Taps3::new(axes, ac, border, p);
    }
}

impl Plan for Bilinear {
    type Tap = Taps2;
    const K: usize = 2;
    fn fill(&self, g: &[f32], taps: &mut [Taps2]) {
        fill2(self.ax, self.ay, self.w, g, taps);
    }
}

impl Plan for Trilinear {
    type Tap = Taps3;
    const K: usize = 3;
    fn fill(&self, g: &[f32], taps: &mut [Taps3]) {
        fill3(self.axes, self.ac, self.border, g, taps);
    }
}

#[multiversion(targets("x86_64+avx512f+avx512vl", "x86_64+avx2+fma"))]
fn eval<T: F32Parts, G: Gather>(taps: &[G], p: &[T], o: &mut [T]) {
    for (o, t) in o.iter_mut().zip(taps) {
        *o = T::gather(t, p);
    }
}

/// `dst[q, ch]` row `r` = the taps of `grid[q]` row `r` read from `src[q, ch]`: `src` is `n x c`
/// planes of `plane` elements, `dst` `n x c` planes of `rows x wo` points, `grid` `n x rows x wo`
/// points of [`Plan::K`] components. Lengths are the caller's to check.
#[allow(clippy::too_many_arguments)]
pub(super) fn run<T: F32Parts, P: Plan>(
    plan: &P,
    src: &[T],
    [n, c, plane]: [usize; 3],
    grid: &[f32],
    [rows, wo]: [usize; 2],
    dst: &mut [T],
    threads: usize,
) {
    let out = rows * wo;
    if out == 0 || c == 0 {
        return;
    }
    let t = threads_for(c * out * size_of::<T>(), threads).min(rows);
    let rb = rows.div_ceil(t);
    for q in 0..n {
        let s = &src[q * c * plane..][..c * plane];
        let g = &grid[q * out * P::K..][..out * P::K];
        let mut work: Vec<(usize, Vec<&mut [T]>)> = (0..rows.div_ceil(rb))
            .map(|k| (k * rb, Vec::with_capacity(c)))
            .collect();
        for pl in dst[q * c * out..][..c * out].chunks_exact_mut(out) {
            for (k, blk) in pl.chunks_mut(rb * wo).enumerate() {
                work[k].1.push(blk);
            }
        }
        try_for_each_run(&mut work, 1, t, |_, run| -> Result<(), Infallible> {
            let mut taps = vec![P::Tap::default(); wo];
            for (r0, chans) in run.iter_mut() {
                for r in 0..chans[0].len() / wo {
                    plan.fill(&g[(*r0 + r) * wo * P::K..][..wo * P::K], &mut taps);
                    for (ch, o) in chans.iter_mut().enumerate() {
                        eval(&taps, &s[ch * plane..][..plane], &mut o[r * wo..][..wo]);
                    }
                }
            }
            Ok(())
        })
        .unwrap_or_else(|e| match e {});
    }
}
