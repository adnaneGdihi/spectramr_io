//! Bilinear sampling with `torch.nn.functional.grid_sample` semantics (CPU, float32), 2-D
//! ([`grid_sample_2d`]) and 3-D trilinear ([`grid_sample_3d`]): `mode="bilinear"`,
//! `padding_mode` `zeros` or `border`, `align_corners` true or false. One padding and bounds rule
//! serves both; the coordinate arithmetic differs because torch's 2-D CPU kernel is vectorised
//! (with FMA contractions) and its 3-D kernel is scalar, and each is reproduced as it is.
//!
//! A different rule from the ITK resampler in this module (`sample.rs`, `run.rs`), with a
//! different oracle: torch normalises coordinates to `[-1, 1]`, weights in float32, reads zeros
//! (or clamps) outside the image instead of ITK's default value past `[-0.5, n - 0.5)`, and sums
//! the four taps in its own order. No low-level helper is shared: ITK lerps in float64 with a
//! skip on a zero weight, torch multiplies every tap in float32.
//!
//! Per output point (torch's `GridSamplerKernel.cpp`, `ApplyGridSample` bilinear 2-D):
//! `x = (g + 1) s` with `s = (W - 1) / 2` (`align_corners`) or `x = fma(g + 1, s, -0.5)` with
//! `s = W / 2`; `border` clamps to `[0, W - 1]` (NaN kept); `w = x - floor x`, `e = 1 - w`,
//! likewise `n`, `s` along H; weights `nw = s e`, `ne = s w`, `sw = n e`, `se = n w`; a tap whose
//! index is outside the image reads 0 (with `border` only the east and south taps can be); the
//! value is the fused chain `fma(se_v, se, fma(sw_v, sw, fma(ne_v, ne, nw_v nw)))` (torch's
//! `Vectorized` `fmadd`s). A NaN coordinate gives NaN.
//!
//! Equivalence: bitwise given the same grid against a torch build whose 2-D kernel runs its
//! AVX2/AVX-512 path, which contracts the two products above into FMAs (`tests/test_grid_sample.py`,
//! four padding x align_corners cases, odd and even sizes, out-of-range and NaN coordinates); a
//! torch build without FMA rounds each product, and is then a tolerance of an ulp or two. The
//! explicit `mul_add` keeps the native result identical on every CPU (a software `fmaf` where the
//! hardware has none). Parallel over planes, bitwise independent of the thread count. Peak memory:
//! none beyond `dst`.

use super::super::super::core::error::{Error, Result};
use super::super::super::core::scoped_par::try_for_each_run;
use multiversion::multiversion;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Padding {
    Zeros,
    Border,
}

impl Padding {
    pub fn parse(s: &str) -> Result<Self> {
        match s {
            "zeros" => Ok(Self::Zeros),
            "border" => Ok(Self::Border),
            _ => Err(Error::Value(format!(
                "padding_mode must be one of ['border', 'zeros'], got {s:?}"
            ))),
        }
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
        match self.clamp {
            Some(hi) if !x.is_nan() => x.max(0.0).min(hi),
            _ => x,
        }
    }

    /// The index if inside the axis, `None` for a tap that reads 0.
    #[inline(always)]
    fn at(self, i: i64) -> Option<usize> {
        (i >= 0 && i < self.n as i64).then_some(i as usize)
    }
}

/// The sampled value of one plane `p` (`h x w`) at the grid point `(gx, gy)`.
#[inline(always)]
fn sample(p: &[f32], w: usize, ax: Axis, ay: Axis, gx: f32, gy: f32) -> f32 {
    let (x, y) = (ax.source(gx), ay.source(gy));
    if x.is_nan() || y.is_nan() {
        return f32::NAN;
    }
    let (xw, yn) = (x.floor(), y.floor());
    let (we, ns) = (x - xw, y - yn);
    let (e, s) = (1.0 - we, 1.0 - ns);
    let (nw, ne, sw, se) = (s * e, s * we, ns * e, ns * we);
    let (ix, iy) = (xw as i64, yn as i64);
    let tap = |cx: Option<usize>, cy: Option<usize>| match (cx, cy) {
        (Some(cx), Some(cy)) => p[cy * w + cx],
        _ => 0.0,
    };
    let (cw, ce, cn, cs) = (ax.at(ix), ax.at(ix + 1), ay.at(iy), ay.at(iy + 1));
    let v = tap(ce, cn).mul_add(ne, tap(cw, cn) * nw);
    tap(ce, cs).mul_add(se, tap(cw, cs).mul_add(sw, v))
}

/// `dst[n, c] = grid_sample(src[n, c], grid[n])` in 3-D (trilinear): `src` `[N, C, D, H, W]`,
/// `grid` `[N, Do, Ho, Wo, 3]` holding `(x, y, z)`, `dst` `[N, C, Do, Ho, Wo]`. torch's 3-D CPU
/// kernel is scalar (no FMA): weights `(x1 - x)(y1 - y)(z1 - z)` and so on as float32 products in
/// its order, the eight taps added to 0 in torch's corner order (top-north-west first, x
/// fastest, then y, then z; t/b along z, n/s along y, w/e along x), a tap outside the volume
/// skipped. Same padding and bounds
/// rule as the 2-D path ([`Axis::at`]).
#[allow(clippy::too_many_arguments)]
pub fn grid_sample_3d(
    src: &[f32],
    dims: [usize; 5],
    grid: &[f32],
    out_dhw: [usize; 3],
    dst: &mut [f32],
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
    if out == 0 || c == 0 {
        return Ok(());
    }
    let border = padding == Padding::Border;
    let (ax, ay, az) = (
        Axis::new(w, padding, align_corners),
        Axis::new(h, padding, align_corners),
        Axis::new(d, padding, align_corners),
    );
    try_for_each_run(dst, out, threads, |first, run| {
        for (k, o) in run.chunks_exact_mut(out).enumerate() {
            let q = first + k;
            let (v, g) = (
                &src[q * vol..][..vol],
                &grid[(q / c) * out * 3..][..out * 3],
            );
            for (o, p) in o.iter_mut().zip(g.as_chunks::<3>().0) {
                let x = source_scalar(p[0], w, align_corners, border);
                let y = source_scalar(p[1], h, align_corners, border);
                let z = source_scalar(p[2], d, align_corners, border);
                let (x0, y0, z0) = (x.floor() as i64, y.floor() as i64, z.floor() as i64);
                let (fx0, fy0, fz0) = (x0 as f32, y0 as f32, z0 as f32);
                let (fx1, fy1, fz1) = ((x0 + 1) as f32, (y0 + 1) as f32, (z0 + 1) as f32);
                let (wx, ex) = (fx1 - x, x - fx0);
                let (ny, sy) = (fy1 - y, y - fy0);
                let (tz, bz) = (fz1 - z, z - fz0);
                let taps = [
                    (x0, y0, z0, wx * ny * tz),
                    (x0 + 1, y0, z0, ex * ny * tz),
                    (x0, y0 + 1, z0, wx * sy * tz),
                    (x0 + 1, y0 + 1, z0, ex * sy * tz),
                    (x0, y0, z0 + 1, wx * ny * bz),
                    (x0 + 1, y0, z0 + 1, ex * ny * bz),
                    (x0, y0 + 1, z0 + 1, wx * sy * bz),
                    (x0 + 1, y0 + 1, z0 + 1, ex * sy * bz),
                ];
                let mut acc = 0f32;
                for (i, j, l, wt) in taps {
                    if let (Some(i), Some(j), Some(l)) = (ax.at(i), ay.at(j), az.at(l)) {
                        acc += v[(l * h + j) * w + i] * wt;
                    }
                }
                *o = acc;
            }
        }
        Ok(())
    })
}

/// One output plane; built for FMA hardware too, where `mul_add` is one instruction (the result
/// is the same fused value either way).
#[multiversion(targets("x86_64+avx512f+avx512vl", "x86_64+avx2+fma"))]
fn sample_plane(p: &[f32], w: usize, ax: Axis, ay: Axis, g: &[f32], d: &mut [f32]) {
    for (o, xy) in d.iter_mut().zip(g.as_chunks::<2>().0) {
        *o = sample(p, w, ax, ay, xy[0], xy[1]);
    }
}

/// `dst[n, c] = grid_sample(src[n, c], grid[n])`: `src` `[N, C, H, W]` (`dims`), `grid`
/// `[N, Ho, Wo, 2]` holding `(x, y)` in `[-1, 1]`, `dst` `[N, C, Ho, Wo]`.
#[allow(clippy::too_many_arguments)]
pub fn grid_sample_2d(
    src: &[f32],
    dims: [usize; 4],
    grid: &[f32],
    out_hw: [usize; 2],
    dst: &mut [f32],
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
    if out == 0 || c == 0 {
        return Ok(());
    }
    let (ax, ay) = (
        Axis::new(w, padding, align_corners),
        Axis::new(h, padding, align_corners),
    );
    try_for_each_run(dst, out, threads, |first, run| {
        for (k, d) in run.chunks_exact_mut(out).enumerate() {
            let q = first + k;
            let (p, g) = (
                &src[q * plane..][..plane],
                &grid[(q / c) * out * 2..][..out * 2],
            );
            sample_plane(p, w, ax, ay, g, d);
        }
        Ok(())
    })
}

#[cfg(test)]
#[path = "grid_sample_tests.rs"]
mod tests;
