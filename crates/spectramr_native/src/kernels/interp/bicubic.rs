//! `torch.nn.functional.interpolate(mode="bicubic", antialias=False)` (CPU, float32): Keys'
//! cubic convolution with `A = -0.75`, `align_corners` true or false, an output size given (no
//! `scale_factor`). A third sibling of the ITK resampler and of [`super::grid_sample`]: torch maps
//! an output index to a source index with `area_pixel_compute_source_index` here, not the
//! `[-1, 1]` normalisation of `grid_sample`, so the two share no coordinate helper.
//!
//! Per axis (torch's `HelperInterpCubic::compute_indices_weights`, `UpSampleKernel.cpp`): scale
//! `s = (n_in - 1) / (n_out - 1)` (align_corners, 0 for one output) or `n_in / n_out`; source
//! `r = s i` or `s (i + 0.5) - 0.5` (no clamp for cubic); `i0 = min(floor r, n_in - 1)`,
//! `t = clamp(r - i0, 0, 1)`; taps `i0 - 1 + j` clamped to `[0, n_in - 1]` with weights
//! `cc2(t + 1)`, `cc1(t)`, `cc1(1 - t)`, `cc2(2 - t)`, `cc1(x) = ((A + 2) x - (A + 3)) x x + 1`,
//! `cc2(x) = ((A x - 5A) x + 8A) x - 4A`. The value is `Σ_y w_y (Σ_x w_x v)`, rows inside, each
//! four-term sum in torch's written order.
//!
//! Equivalence: bitwise against torch 2.13 CPU on an x86-64 build whose `UpSampleKernel.cpp` is
//! compiled with FMA contraction (its AVX2/AVX-512 kernels): the source index, the first two
//! Horner steps of each polynomial and three of the four products of each sum are fused, found
//! by matching torch's taps on delta inputs and reproduced with `mul_add` (the same bits on
//! every CPU); a torch build that does not contract differs by an ulp or two. Parallel over planes, bitwise independent of the thread
//! count. Peak memory: the two axes' tap tables beyond `dst`.

use super::super::super::core::error::{Error, Result};
use super::super::super::core::scoped_par::try_for_each_run;

const A: f32 = -0.75;

fn cc1(x: f32) -> f32 {
    (A + 2.0).mul_add(x, -(A + 3.0)) * x * x + 1.0
}

fn cc2(x: f32) -> f32 {
    A.mul_add(x, -(5.0 * A)).mul_add(x, 8.0 * A) * x - 4.0 * A
}

/// torch's `t0 w0 + t1 w1 + t2 w2 + t3 w3` as its build contracts it.
#[inline(always)]
fn sum4(t: [f32; 4], w: [f32; 4]) -> f32 {
    t[3].mul_add(w[3], t[2].mul_add(w[2], t[0].mul_add(w[0], t[1] * w[1])))
}

/// One output index's four `(source index, weight)` taps along an axis.
type Taps = [(usize, f32); 4];

fn axis_taps(n_in: usize, n_out: usize, align_corners: bool) -> Vec<Taps> {
    let scale = if align_corners {
        if n_out > 1 {
            (n_in as f32 - 1.0) / (n_out as f32 - 1.0)
        } else {
            0.0
        }
    } else {
        n_in as f32 / n_out as f32
    };
    let last = n_in as i64 - 1;
    (0..n_out)
        .map(|i| {
            let r = if align_corners {
                scale * i as f32
            } else {
                scale.mul_add(i as f32 + 0.5, -0.5)
            };
            let i0 = (r.floor() as i64).min(last);
            let t = (r - i0 as f32).clamp(0.0, 1.0);
            let w = [cc2(t + 1.0), cc1(t), cc1(1.0 - t), cc2((1.0 - t) + 1.0)];
            std::array::from_fn(|j| ((i0 - 1 + j as i64).clamp(0, last) as usize, w[j]))
        })
        .collect()
}

/// `dst[p] = interpolate(src[p], (Ho, Wo), "bicubic", align_corners)` for every `h x w` plane
/// `p` of `src` (`planes * h * w`), `dst` `planes * Ho * Wo`.
pub fn bicubic(
    src: &[f32],
    [planes, h, w]: [usize; 3],
    [ho, wo]: [usize; 2],
    dst: &mut [f32],
    align_corners: bool,
    threads: usize,
) -> Result<()> {
    if src.len() != planes * h * w || dst.len() != planes * ho * wo {
        return Err(Error::Value(format!(
            "bicubic: src {} for [{planes}, {h}, {w}], dst {} for [{planes}, {ho}, {wo}]",
            src.len(),
            dst.len()
        )));
    }
    if dst.is_empty() {
        return Ok(());
    }
    if h == 0 || w == 0 {
        return Err(Error::Value("bicubic: an empty input plane".into()));
    }
    let (ty, tx) = (
        axis_taps(h, ho, align_corners),
        axis_taps(w, wo, align_corners),
    );
    try_for_each_run(dst, ho * wo, threads, |first, run| -> Result<()> {
        for (k, o) in run.chunks_exact_mut(ho * wo).enumerate() {
            let v = &src[(first + k) * h * w..][..h * w];
            for (row, wy) in o.chunks_exact_mut(wo).zip(&ty) {
                for (out, wx) in row.iter_mut().zip(&tx) {
                    let cx = wx.map(|(_, c)| c);
                    let inner = |y: usize| sum4(wx.map(|(x, _)| v[y * w + x]), cx);
                    let acc = sum4(wy.map(|(y, _)| inner(y)), wy.map(|(_, c)| c));
                    *out = acc;
                }
            }
        }
        Ok(())
    })
}
