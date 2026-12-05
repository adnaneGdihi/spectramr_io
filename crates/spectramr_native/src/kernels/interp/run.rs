//! The two `ResampleImageFilter` loops, per channel, parallel over output planes.
//!
//! Linear transforms (`LinearThreadedGenerateData`): for each output scanline (fixed `j, k`) the
//! continuous input index of `i = 0` and of `i = N0` (one past the end) are mapped through the
//! full chain, and voxel `i` samples at `start + (i / N0) * (end - start)`. The per-line pair is
//! precomputed once per call (`48 * Y * Z` bytes).
//! Non-linear (`NonlinearThreadedGenerateData`, the B-spline transform): every voxel's index is
//! mapped to a point, through the transform, and to a continuous input index.
//! Each output voxel depends only on its own index, so the result is bitwise independent of the
//! thread count and the plane split.

use super::super::super::core::error::{Error, Result};
use super::super::super::core::scoped_par;
use super::Interp;
use super::Pixel;
use super::bspline_field::Field;
use super::grid::{Maps, PointMap};
use super::prefilter;
use super::sample::{Vol, bspline, linear, nearest};

/// How an output point becomes an input point.
pub enum Map<'a> {
    /// An affine chain applied in order (empty: identity).
    Chain(&'a [PointMap]),
    /// A B-spline transform.
    BSpline(&'a Field<'a>),
}

fn chain(t: &[PointMap], p: [f64; 3]) -> [f64; 3] {
    t.iter().fold(p, |q, a| a.apply(q))
}

/// Per-scanline `(start, end - start)` for a linear chain.
fn scanlines(input: &Maps, output: &Maps, t: &[PointMap]) -> Vec<[f64; 6]> {
    let [n0, ny, nz] = output.size;
    let mut lines = Vec::with_capacity(ny * nz);
    for j in 0..ny {
        for k in 0..nz {
            let ci = |i: f64| input.cindex(chain(t, output.point([i, j as f64, k as f64])));
            let (s, e) = (ci(0.0), ci(n0 as f64));
            lines.push([s[0], s[1], s[2], e[0] - s[0], e[1] - s[1], e[2] - s[2]]);
        }
    }
    lines
}

/// Resample every channel of `src` (`channels x input.size`) into `dst` (`channels x output.size`).
#[allow(clippy::too_many_arguments)]
pub fn run<T: Pixel>(
    src: &[T],
    input: &Maps,
    dst: &mut [T],
    output: &Maps,
    channels: usize,
    map: Map<'_>,
    interp: Interp,
    default: f64,
    threads: usize,
) -> Result<()> {
    let n_in: usize = input.size.iter().product();
    let n_out: usize = output.size.iter().product();
    if src.len() != channels * n_in || dst.len() != channels * n_out {
        return Err(Error::Value(format!(
            "buffers of {} and {} elements do not hold {channels} channels of {:?} and {:?}",
            src.len(),
            dst.len(),
            input.size,
            output.size
        )));
    }
    if interp != Interp::Nearest && !T::FLOAT {
        return Err(Error::Value(format!(
            "{interp:?} interpolation needs a float32 or float64 image"
        )));
    }
    if n_out == 0 {
        return Ok(());
    }
    let fill = T::from_default(default);
    if n_in == 0 {
        dst.fill(fill);
        return Ok(());
    }
    let lines = match map {
        Map::Chain(t) => Some(scanlines(input, output, t)),
        Map::BSpline(_) => None,
    };
    let [n0, ny, nz] = output.size;
    let plane = ny * nz;
    let mut coef = if interp == Interp::BSpline {
        vec![0f64; n_in]
    } else {
        Vec::new()
    };
    for c in 0..channels {
        let s = &src[c * n_in..(c + 1) * n_in];
        if interp == Interp::BSpline {
            prefilter::coefficients(s, input.size, &mut coef, threads);
        }
        let vol = Vol {
            data: s,
            size: input.size,
        };
        let cv = Vol {
            data: &coef[..],
            size: input.size,
        };
        let out = &mut dst[c * n_out..(c + 1) * n_out];
        scoped_par::try_for_each_run(out, plane, threads, |first, run| -> Result<()> {
            for (di, row) in run.chunks_mut(plane).enumerate() {
                let i = first + di;
                for (jk, o) in row.iter_mut().enumerate() {
                    let ci = if let Some(l) = &lines {
                        let v = &l[jk];
                        let alpha = i as f64 / n0 as f64;
                        [
                            v[0] + alpha * v[3],
                            v[1] + alpha * v[4],
                            v[2] + alpha * v[5],
                        ]
                    } else if let Map::BSpline(f) = &map {
                        let idx = [i as f64, (jk / nz) as f64, (jk % nz) as f64];
                        input.cindex(f.map(output.point(idx)))
                    } else {
                        [f64::NAN; 3]
                    };
                    *o = if !input.inside(ci) {
                        fill
                    } else {
                        match interp {
                            Interp::Nearest => nearest(&vol, ci).nearest_out(),
                            Interp::Linear => T::from_interp(linear(&vol, ci)),
                            Interp::BSpline => T::from_interp(bspline(&cv, ci)),
                        }
                    };
                }
            }
            Ok(())
        })?;
    }
    Ok(())
}
