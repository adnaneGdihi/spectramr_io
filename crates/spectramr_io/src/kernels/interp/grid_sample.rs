//! Bilinear sampling with `torch.nn.functional.grid_sample` semantics (CPU, float32 or complex64
//! read as two float32 parts), 2-D ([`grid_sample_2d`]) and 3-D trilinear ([`grid_sample_3d`]):
//! `mode="bilinear"`, `padding_mode` `zeros` or `border`, `align_corners` true or false. One
//! padding and bounds rule serves both; the coordinate arithmetic differs because torch's 2-D CPU
//! kernel is vectorised (with FMA contractions) and its 3-D kernel is scalar, and each is
//! reproduced as it is.
//!
//! A different rule from the ITK resampler in this module (`sample.rs`, `run.rs`), with a
//! different oracle: torch normalises coordinates to `[-1, 1]`, weights in float32, reads zeros
//! (or clamps) outside the image instead of ITK's default value past `[-0.5, n - 0.5)`, and sums
//! the four taps in its own order. No low-level helper is shared: ITK lerps in float64 with a
//! skip on a zero weight, torch multiplies every tap in float32.
//!
//! Per output point (torch's `GridSamplerKernel.cpp`, `ApplyGridSample` bilinear 2-D):
//! `x = (g + 1) s` with `s = (W - 1) / 2` (`align_corners`) or `x = fma(g + 1, s, -0.5)` with
//! `s = W / 2`; `border` clamps to `[0, W - 1]` (a NaN to 0, ±inf to the edge, as torch's
//! vectorised clamp); `w = x - floor x`, `e = 1 - w`,
//! likewise `n`, `s` along H; weights `nw = s e`, `ne = s w`, `sw = n e`, `se = n w`; a tap whose
//! index is outside the image reads 0 (with `border` only the east and south taps can be); the
//! value is the fused chain `fma(se_v, se, fma(sw_v, sw, fma(ne_v, ne, nw_v nw)))` (torch's
//! `Vectorized` `fmadd`s). Under `zeros` a non-finite source coordinate (NaN, ±inf, or any `g`
//! on a size-1 axis with `align_corners`, `inf · 0`) gives NaN where torch does, written as the
//! canonical NaN (`canon.rs`) where torch keeps x86's sign and payload; under `border` the clamped
//! value is finite.
//!
//! A point's taps (indices, validity, weights) are made once and read for every channel; a
//! complex channel ([`F32Parts`]) evaluates the same chain on `.re` and on `.im`, so its parts are
//! bitwise the real kernel's on each part (`grid_sample_rows.rs`). `grid_sample_run.rs` is parallel
//! over the points of the batch. The 2-D sampler runs eight points at a time on AVX2 + FMA hosts,
//! chosen at run time (`grid_sample_avx2.rs`, the same chain, bitwise); the 3-D loops are
//! dispatched to AVX-512 or AVX2.
//!
//! Equivalence: bitwise given the same grid against a torch build whose 2-D kernel runs its
//! AVX2/AVX-512 path, which contracts the two products above into FMAs (`tests/test_grid_sample.py`,
//! four padding x align_corners cases, odd and even sizes, out-of-range and NaN coordinates); a
//! torch build without FMA rounds each product, and is then a tolerance of an ulp or two. The
//! explicit `mul_add` keeps the native result identical on every CPU (a software `fmaf` where the
//! hardware has none). Bitwise independent of the thread count. Peak memory: the
//! taps of 256 points per thread (at most 104 B a point) beyond `dst`.

use super::super::super::core::error::{Error, Result};
use super::super::super::core::names::{List, Names};

#[cfg(target_arch = "x86_64")]
#[path = "grid_sample_avx2.rs"]
mod avx2;
#[path = "grid_sample_rows.rs"]
mod rows;
#[path = "grid_sample_run.rs"]
mod run;
pub use rows::{F32Parts, Gather};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Padding {
    Zeros,
    Border,
}

impl Padding {
    pub fn parse(s: &str) -> Result<Self> {
        const NAMES: Names<Padding> = Names::pairs(
            &[("border", Padding::Border), ("zeros", Padding::Zeros)],
            "padding_mode must be one of {legal}, got {name:?}",
            List::Brackets,
        );
        Ok(NAMES.parse(s)?)
    }
}

/// One axis's source-coordinate rule.
#[derive(Clone, Copy)]
struct Axis {
    n: usize,
    scale: f32,
    shift: bool,
    clamp: Option<f32>,
}

/// torch's scalar `grid_sampler_compute_source_index` (`GridSampler.h`, the 3-D CPU kernel):
/// `((g + 1) / 2) (n - 1)` or `((g + 1) n - 1) / 2`, border clamped with `std::min/max` (a NaN
/// clamps to `n - 1`), then `safe_downgrade_to_int_range` (a non-finite or out-of-`int` value
/// becomes -100, outside every axis).
fn source_scalar(g: f32, n: usize, align_corners: bool, border: bool) -> f32 {
    let nf = n as f32;
    let mut x = if align_corners {
        ((g + 1.0) / 2.0) * (nf - 1.0)
    } else {
        ((g + 1.0) * nf - 1.0) / 2.0
    };
    if border {
        let lo = if x < 0.0 { 0.0 } else { x };
        let hi = nf - 1.0;
        x = if lo < hi { lo } else { hi };
    }
    if !x.is_finite() || x > (i32::MAX - 1) as f32 || x < i32::MIN as f32 {
        -100.0
    } else {
        x
    }
}

impl Axis {
    fn new(n: usize, padding: Padding, align_corners: bool) -> Self {
        let scale = if align_corners {
            (n as f32 - 1.0) / 2.0
        } else {
            n as f32 / 2.0
        };
        let clamp = (padding == Padding::Border).then_some(n as f32 - 1.0);
        Self {
            n,
            scale,
            shift: !align_corners,
            clamp,
        }
    }

    #[inline(always)]
    fn source(self, g: f32) -> f32 {
        // torch's `fmadd(in + 1, scale, -0.5)` (align_corners false) or `(in + 1) * scale`.
        let x = if self.shift {
            (g + 1.0).mul_add(self.scale, -0.5)
        } else {
            (g + 1.0) * self.scale
        };
        // `f32::max` takes the 0 over a NaN, as torch's border clamp does.
        match self.clamp {
            Some(hi) => x.max(0.0).min(hi),
            None => x,
        }
    }

    /// The index if inside the axis, `None` for a tap that reads 0.
    #[inline(always)]
    fn at(self, i: i64) -> Option<usize> {
        (i >= 0 && i < self.n as i64).then_some(i as usize)
    }
}

/// `dst[n, c] = grid_sample(src[n, c], grid[n])` in 3-D (trilinear): `src` `[N, C, D, H, W]`,
/// `grid` `[N, Do, Ho, Wo, 3]` holding `(x, y, z)`, `dst` `[N, C, Do, Ho, Wo]`. torch's 3-D CPU
/// kernel is scalar (no FMA): weights `(x1 - x)(y1 - y)(z1 - z)` and so on as float32 products in
/// its order, the eight taps added to 0 in torch's corner order (top-north-west first, x
/// fastest, then y, then z; t/b along z, n/s along y, w/e along x), a tap outside the volume
/// skipped. Same padding and bounds rule as the 2-D path ([`Axis::at`]).
#[allow(clippy::too_many_arguments)]
pub fn grid_sample_3d<T: F32Parts>(
    src: &[T],
    dims: [usize; 5],
    grid: &[f32],
    out_dhw: [usize; 3],
    dst: &mut [T],
    padding: Padding,
    align_corners: bool,
    threads: usize,
) -> Result<()> {
    let [n, c, d, h, w] = dims;
    let out = out_dhw.iter().product::<usize>();
    let vol = d * h * w;
    if src.len() != n * c * vol || grid.len() != n * out * 3 || dst.len() != n * c * out {
        return Err(Error::Value(format!(
            "grid_sample_3d: src {} for {dims:?}, grid {} for [{n}, {out_dhw:?}, 3], dst {}",
            src.len(),
            grid.len(),
            dst.len()
        )));
    }
    let axes = [
        Axis::new(w, padding, align_corners),
        Axis::new(h, padding, align_corners),
        Axis::new(d, padding, align_corners),
    ];
    let border = padding == Padding::Border;
    let plan = run::Trilinear {
        axes,
        ac: align_corners,
        border,
    };
    run::run(&plan, src, [n, c, vol], grid, out, dst, threads);
    Ok(())
}

/// `dst[n, c] = grid_sample(src[n, c], grid[n])`: `src` `[N, C, H, W]` (`dims`), `grid`
/// `[N, Ho, Wo, 2]` holding `(x, y)` in `[-1, 1]`, `dst` `[N, C, Ho, Wo]`.
#[allow(clippy::too_many_arguments)]
pub fn grid_sample_2d<T: F32Parts>(
    src: &[T],
    dims: [usize; 4],
    grid: &[f32],
    out_hw: [usize; 2],
    dst: &mut [T],
    padding: Padding,
    align_corners: bool,
    threads: usize,
) -> Result<()> {
    let [n, c, h, w] = dims;
    let [ho, wo] = out_hw;
    let (plane, out) = (h * w, ho * wo);
    if src.len() != n * c * plane || grid.len() != n * out * 2 || dst.len() != n * c * out {
        return Err(Error::Value(format!(
            "grid_sample: src {} for {dims:?}, grid {} for [{n}, {ho}, {wo}, 2], dst {} \
             for [{n}, {c}, {ho}, {wo}]",
            src.len(),
            grid.len(),
            dst.len()
        )));
    }
    let plan = run::Bilinear {
        ax: Axis::new(w, padding, align_corners),
        ay: Axis::new(h, padding, align_corners),
        w,
        #[cfg(target_arch = "x86_64")]
        simd: avx2::usable(plane),
    };
    run::run(&plan, src, [n, c, plane], grid, out, dst, threads);
    Ok(())
}

#[cfg(test)]
#[path = "grid_sample_tests.rs"]
mod tests;
