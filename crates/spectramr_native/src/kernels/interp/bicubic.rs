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
//! Equivalence: bitwise against torch 2.13 CPU dispatched to its AVX-512 or AVX2 kernel (checked
//! under `ATEN_CPU_CAPABILITY=avx512` and `=avx2`): the source index, the first two Horner steps
//! of each polynomial and three of the four products of each sum are fused there, found on delta
//! inputs and reproduced with `mul_add` (the same bits on every CPU). torch's `DEFAULT` kernel
//! does not fuse and differs by an ulp or two. Separable: the row sums `Σ_x w_x v` of every source
//! row are made once into an `H x Wo` scratch, then summed down the columns, the same products in
//! the same order as the direct form. Parallel over planes, or over rows within a plane when
//! there are fewer planes than threads; bitwise independent of the thread count; dispatched at
//! run time to AVX-512 or AVX2+FMA, where `mul_add` is one instruction. Peak memory: the two
//! axes' tap tables and one `H x Wo` scratch per thread beyond `dst`.

use super::super::super::core::error::{Error, Result};
use super::super::super::core::scoped_par::{threads_for, try_for_each_run};
use multiversion::multiversion;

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

/// The horizontal pass of `rows` source rows (from `first`): `tmp[y][ox] = Σ_x w_x v[y][x]`.
#[multiversion(targets("x86_64+avx512f+avx512vl", "x86_64+avx2+fma"))]
fn rows_x(v: &[f32], w: usize, tx: &[Taps], first: usize, tmp: &mut [f32]) {
    let wo = tx.len();
    for (j, row) in tmp.chunks_exact_mut(wo).enumerate() {
        let src = &v[(first + j) * w..][..w];
        for (out, wx) in row.iter_mut().zip(tx) {
            *out = sum4(wx.map(|(x, _)| src[x]), wx.map(|(_, c)| c));
        }
    }
}

/// The vertical pass of output rows from `first`: `o[oy][ox] = Σ_y w_y tmp[y][ox]`.
#[multiversion(targets("x86_64+avx512f+avx512vl", "x86_64+avx2+fma"))]
fn rows_y(tmp: &[f32], wo: usize, ty: &[Taps], first: usize, o: &mut [f32]) {
    for (row, wy) in o.chunks_exact_mut(wo).zip(&ty[first..]) {
        let c = wy.map(|(_, c)| c);
        for (ox, out) in row.iter_mut().enumerate() {
            *out = sum4(wy.map(|(y, _)| tmp[y * wo + ox]), c);
        }
    }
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
    let t = threads_for((planes * (h + ho) * wo) * size_of::<f32>(), threads);
    if planes >= t {
        return try_for_each_run(dst, ho * wo, t, |first, run| -> Result<()> {
            let mut tmp = vec![0f32; h * wo];
            for (k, o) in run.chunks_exact_mut(ho * wo).enumerate() {
                rows_x(&src[(first + k) * h * w..][..h * w], w, &tx, 0, &mut tmp);
                rows_y(&tmp, wo, &ty, 0, o);
            }
            Ok(())
        });
    }
    // Fewer planes than threads: each pass row-parallel within the plane.
    let mut tmp = vec![0f32; h * wo];
    for (v, o) in src.chunks_exact(h * w).zip(dst.chunks_exact_mut(ho * wo)) {
        try_for_each_run(&mut tmp, wo, t, |first, run| -> Result<()> {
            rows_x(v, w, &tx, first, run);
            Ok(())
        })?;
        try_for_each_run(o, wo, t, |first, run| -> Result<()> {
            rows_y(&tmp, wo, &ty, first, run);
            Ok(())
        })?;
    }
    Ok(())
}
