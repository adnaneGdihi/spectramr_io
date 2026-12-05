//! 2-D bilinear sampling with `torch.nn.functional.grid_sample` semantics (CPU, float32):
//! `mode="bilinear"`, `padding_mode` `zeros` or `border`, `align_corners` true or false.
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
//! Equivalence: bitwise given the same grid (`tests/test_grid_sample.py`, four padding x
//! align_corners cases, odd and even sizes, out-of-range and NaN coordinates). Parallel over
//! planes, bitwise independent of the thread count. Peak memory: none beyond `dst`.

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
mod tests {
    use super::*;

    #[test]
    fn identity_grid_with_align_corners_returns_the_plane() {
        let (h, w) = (5, 4);
        let src: Vec<f32> = (0..h * w).map(|i| i as f32 * 0.25 - 1.0).collect();
        let lin = |n: usize, i: usize| -1.0 + 2.0 * i as f32 / (n - 1) as f32;
        let grid: Vec<f32> = (0..h)
            .flat_map(|y| (0..w).flat_map(move |x| [lin(w, x), lin(h, y)]))
            .collect();
        for pad in [Padding::Zeros, Padding::Border] {
            let mut dst = vec![0f32; h * w];
            grid_sample_2d(&src, [1, 1, h, w], &grid, [h, w], &mut dst, pad, true, 1).unwrap();
            for (a, b) in dst.iter().zip(&src) {
                assert!((a - b).abs() < 1e-6, "{a} {b}");
            }
        }
    }

    #[test]
    fn outside_reads_zero_or_the_edge_and_thread_count_is_bitwise() {
        let (n, c, h, w) = (2, 3, 7, 6);
        let src: Vec<f32> = (0..n * c * h * w)
            .map(|i| (i as f32 * 0.37).sin())
            .collect();
        let grid: Vec<f32> = (0..n * 9 * 5 * 2)
            .map(|i| (i as f32 * 0.731).sin() * 1.6)
            .collect();
        for pad in [Padding::Zeros, Padding::Border] {
            for ac in [false, true] {
                let run = |t| {
                    let mut d = vec![0f32; n * c * 45];
                    grid_sample_2d(&src, [n, c, h, w], &grid, [9, 5], &mut d, pad, ac, t).unwrap();
                    d
                };
                let one = run(1);
                assert!(one.iter().all(|v| v.is_finite()));
                assert_eq!(one, run(4));
            }
        }
        let mut d = [0f32; 1];
        grid_sample_2d(
            &[1.0; 4],
            [1, 1, 2, 2],
            &[5.0, 5.0],
            [1, 1],
            &mut d,
            Padding::Zeros,
            true,
            1,
        )
        .unwrap();
        assert_eq!(d[0], 0.0);
        grid_sample_2d(
            &[3.0; 4],
            [1, 1, 2, 2],
            &[5.0, 5.0],
            [1, 1],
            &mut d,
            Padding::Border,
            true,
            1,
        )
        .unwrap();
        assert_eq!(d[0], 3.0);
        grid_sample_2d(
            &[3.0; 4],
            [1, 1, 2, 2],
            &[f32::NAN, 0.0],
            [1, 1],
            &mut d,
            Padding::Border,
            false,
            1,
        )
        .unwrap();
        assert!(d[0].is_nan());
    }
}
