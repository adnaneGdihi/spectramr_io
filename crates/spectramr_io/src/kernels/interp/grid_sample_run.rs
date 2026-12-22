//! The point driver of [`super::grid_sample_2d`] and [`super::grid_sample_3d`]. The output points
//! of the whole batch are cut into one run per thread; the taps of [`CHUNK`] points are made once
//! into a per-thread buffer and then read for every channel, so the coordinate work is once per
//! point instead of once per channel. Each point's value depends on its grid point and its source
//! plane only, so the result does not depend on the thread count. Both loops are built for FMA
//! hardware too, where `mul_add` is one instruction (the same fused value either way). The compiler
//! keeps the 2-D loops scalar, so AVX2 hosts take `grid_sample_avx2.rs` instead, bitwise the loops
//! here.

use super::super::super::super::core::scoped_par::{threads_for, try_for_each_owned};
use super::Axis;
#[cfg(target_arch = "x86_64")]
use super::avx2;
use super::rows::{F32Parts, Gather, Taps2, Taps3};
use multiversion::multiversion;
use std::convert::Infallible;

/// Points whose taps are held at once.
const CHUNK: usize = 256;

/// How grid points become taps.
pub(super) trait Plan: Sync {
    type Tap: Gather + Copy + Default + Send;
    /// Grid components per point; a point has `2^K` taps.
    const K: usize;
    fn fill(&self, g: &[f32], taps: &mut [Self::Tap]);

    /// `outs[ch]` = the points `g` read from plane `ch` of `src`, for every channel.
    fn sample<T: F32Parts>(&self, g: &[f32], src: &[T], plane: usize, outs: &mut [&mut [T]]) {
        by_taps(self, g, src, plane, outs)
    }
}

/// [`Plan::sample`] through [`Plan::fill`]ed taps, on any CPU.
fn by_taps<T: F32Parts, P: Plan + ?Sized>(
    plan: &P,
    g: &[f32],
    src: &[T],
    plane: usize,
    outs: &mut [&mut [T]],
) {
    let points = g.len() / P::K;
    let mut taps = vec![P::Tap::default(); points.min(CHUNK)];
    for at in (0..points).step_by(CHUNK) {
        let m = CHUNK.min(points - at);
        plan.fill(&g[at * P::K..][..m * P::K], &mut taps[..m]);
        for (ch, o) in outs.iter_mut().enumerate() {
            eval(&taps[..m], &src[ch * plane..][..plane], &mut o[at..][..m]);
        }
    }
}

pub(super) struct Bilinear {
    pub ax: Axis,
    pub ay: Axis,
    pub w: usize,
    /// Take the AVX2 path ([`avx2::usable`]).
    #[cfg(target_arch = "x86_64")]
    pub simd: bool,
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
    fn sample<T: F32Parts>(&self, g: &[f32], src: &[T], plane: usize, outs: &mut [&mut [T]]) {
        #[cfg(target_arch = "x86_64")]
        if self.simd {
            return avx2::sample(self, g, src, plane, outs);
        }
        by_taps(self, g, src, plane, outs)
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

/// The points of one sample from point `at` of the batch: their window of each channel.
type Piece<'a, T> = (usize, Vec<&'a mut [T]>);

/// `dst` as runs of `per` points of the batch, run `k` holding the points `k * per ..`.
fn cut<T>(dst: &mut [T], c: usize, out: usize, per: usize) -> Vec<Vec<Piece<'_, T>>> {
    let mut runs = Vec::new();
    runs.resize_with((dst.len() / c).div_ceil(per), Vec::new);
    for (q, sample) in dst.chunks_exact_mut(c * out).enumerate() {
        let mut rest: Vec<&mut [T]> = sample.chunks_exact_mut(out).collect();
        let (mut at, last) = (q * out, (q + 1) * out);
        while at < last {
            let end = ((at / per + 1) * per).min(last);
            let outs = rest.iter_mut().filter_map(|r| r.split_off_mut(..end - at));
            runs[at / per].push((at, outs.collect()));
            at = end;
        }
    }
    runs
}

/// `dst[q, ch]` = the taps of `grid[q]` read from `src[q, ch]`: `src` is `n x c` planes of `plane`
/// elements, `dst` `n x c` planes of `out` points, `grid` `n x out` points of [`Plan::K`]
/// components. Lengths are the caller's to check.
pub(super) fn run<T: F32Parts, P: Plan>(
    plan: &P,
    src: &[T],
    [n, c, plane]: [usize; 3],
    grid: &[f32],
    out: usize,
    dst: &mut [T],
    threads: usize,
) {
    if n * c * out == 0 {
        return;
    }
    // Per point: its grid components, and per channel its taps and its value.
    let touched = P::K * size_of::<f32>() + c * ((1 << P::K) + 1) * size_of::<T>();
    let t = threads_for(n * out * touched, threads);
    let per = (n * out).div_ceil(t).next_multiple_of(64);
    try_for_each_owned(cut(dst, c, out, per), t, |run| -> Result<(), Infallible> {
        for (at, mut outs) in run {
            let g = &grid[at * P::K..][..outs[0].len() * P::K];
            let s = &src[at / out * c * plane..][..c * plane];
            plan.sample(g, s, plane, &mut outs);
        }
        Ok(())
    })
    .unwrap_or_else(|e| match e {});
}
