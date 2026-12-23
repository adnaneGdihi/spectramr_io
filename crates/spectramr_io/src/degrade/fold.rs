//! D56 `fov_foldover` (`catalogue/sequence_fov.py`, `SLICE_2D`): wrap-around along phase encode
//! of anatomy outside a field of view `FOV' = E (1 - max_reduction θ)` px, `E` the object's
//! extent.
//!
//! Per sample: the support is where the projection `sum |x|` over coils and readout exceeds 0.1
//! of its maximum, `E = max(last - first + 1, 1)` and the centre `(first + last) / 2` (no support:
//! `E = 1`, centre `H / 2`). The PE axis is zero-padded to `3 H`, filtered in centred k-space by
//! `1 + 2 (cos a + cos 2a)`, `a = 2π f FOV'` (the replicas `k = -2..2`), cropped back to the middle
//! `H`, and kept on the window `-FOV'/2 <= y - centre < FOV'/2` (zero elsewhere). A real input
//! gets the real part back (signed), a complex one the complex result, as the owner's. θ = 0
//! returns `x`; `axes` must be `pe` (`slice` and `both` fold kz, which a slice has not).
//!
//! Deterministic, no draws. Equivalence: the projection sums in float64 where torch sums float32
//! (a support edge can move only when a profile value lands within an ulp of the threshold); the
//! FFT pair `FFT_RTOL`. Peak memory: one complex copy padded to `3 H` plus the FFT tiles.

use super::super::core::error::{Error, Result};
use super::super::core::names::{List, Names};
use super::super::kernels::fft::Dir;
use super::super::kernels::math::canon::{canon, canon_c};
use super::super::kernels::math::elementwise::mul_real;
use super::kspace::{Mul, Per, abs, centred_freqs, fftc, scale};
use super::{C32, Ctx, DataMut};

/// `(centre, extent)` of each sample's support along `H`, from `|x|`'s per-line sums.
fn support(mag: impl Fn(usize) -> f32, shape: [usize; 4]) -> Vec<(f32, f32)> {
    let [b, c, h, w] = shape;
    (0..b)
        .map(|s| {
            let prof: Vec<f64> = (0..h)
                .map(|y| {
                    (0..c)
                        .flat_map(|k| (0..w).map(move |x| ((s * c + k) * h + y) * w + x))
                        .map(|i| f64::from(mag(i)))
                        .sum()
                })
                .collect();
            // Not peak_abs: the profile is float64 sums, and a float32 peak would move the 10 % cut.
            let top = prof.iter().fold(f64::NEG_INFINITY, |m, &v| {
                if v.is_nan() || m.is_nan() {
                    f64::NAN
                } else {
                    m.max(v)
                }
            });
            let on: Vec<usize> = (0..h).filter(|&y| prof[y] > 0.1 * top).collect();
            let (first, last) = (
                on.first().copied().unwrap_or(h),
                on.last().copied().unwrap_or(0),
            );
            let ext = (last as i64 - first as i64 + 1).max(1) as f32;
            ((first + last) as f32 / 2.0, ext)
        })
        .collect()
}

/// `axes` as `(folds kz, folds ky)`.
const AXES: Names<(bool, bool)> = Names::pairs(
    &[
        ("both", (true, true)),
        ("pe", (false, true)),
        ("slice", (true, false)),
    ],
    "axes must be one of {legal}, got {name:?}",
    List::Brackets,
);

super::op::opts!(Core FovFoldover = "fov_foldover" by fov_foldover {
    axes: String = opt_str("pe"),
    max_reduction: f64 = opt(0.5),
});

/// The checked `axes` as `(folds kz, folds ky)`.
pub(crate) fn fold_axes(o: &FovFoldover) -> Result<(bool, bool)> {
    Ok(AXES.parse(o.axes.as_str())?)
}

/// `f32(1 - max_reduction θ)`, the factor of the object's extent.
pub(crate) fn shrink_of(o: &FovFoldover, theta: f64) -> f32 {
    (1.0 - o.max_reduction * theta) as f32
}

/// The FOV shrink `f32(1 - max_reduction θ)` after the options are checked; `None` when the
/// op returns `x` (θ = 0 or a one-line slice).
pub(crate) fn fold_shrink(o: &FovFoldover, ctx: &Ctx) -> Result<Option<f32>> {
    let axes = o.axes.as_str();
    if fold_axes(o)?.0 {
        return Err(Error::Value(format!(
            "axes={axes:?} folds kz, which only a 3-D acquisition encodes; mode slice_2d can \
             fold 'pe' only"
        )));
    }
    let h = ctx.shape[2];
    if ctx.theta == 0.0 || h == 1 {
        return Ok(None);
    }
    Ok(Some(shrink_of(o, ctx.theta)))
}

fn fov_foldover(o: &FovFoldover, ctx: &Ctx, out: DataMut) -> Result<()> {
    let Some(shrink) = fold_shrink(o, ctx)? else {
        return Ok(());
    };
    let sup = supports(&out, ctx.shape);
    fold_lines(out, ctx.shape, &sup, shrink, ctx.threads)
}

/// The `(centre, extent)` of each sample's support along `H` of the `(B, C, H, W)` data.
pub(crate) fn supports(data: &DataMut, shape: [usize; 4]) -> Vec<(f32, f32)> {
    match data {
        DataMut::Complex(z) => support(|i| abs(z[i]), shape),
        DataMut::Real(x) => support(|i| x[i].abs(), shape),
    }
}

/// Fold `out` along `H` in place with the FOV `extent * shrink` centred on each sample's support.
pub(crate) fn fold_lines(
    mut out: DataMut,
    shape: [usize; 4],
    sup: &[(f32, f32)],
    shrink: f32,
    threads: usize,
) -> Result<()> {
    let [b, c, h, w] = shape;
    let n3 = 3 * h;
    let mut pad = vec![C32::new(0.0, 0.0); b * c * n3 * w];
    for p in 0..b * c {
        let dst = &mut pad[(p * n3 + h) * w..][..h * w];
        match &out {
            DataMut::Complex(z) => dst.copy_from_slice(&z[p * h * w..][..h * w]),
            DataMut::Real(x) => {
                for (d, &v) in dst.iter_mut().zip(&x[p * h * w..][..h * w]) {
                    *d = C32::new(v, 0.0);
                }
            }
        }
    }
    let fov: Vec<f32> = sup.iter().map(|&(_, e)| e * shrink).collect();
    let (f, two_pi) = (centred_freqs(n3), std::f64::consts::TAU as f32);
    let gain: Vec<f32> = fov
        .iter()
        .flat_map(|&v| {
            f.iter().map(move |&fy| {
                let a = two_pi * fy * v;
                1.0 + 2.0 * ((0.0 + a.cos()) + (2.0 * a).cos())
            })
        })
        .collect();
    let shape3 = [b, c, n3, w];
    fftc(&mut pad, n3, w, &[1], Dir::Forward, threads)?;
    scale(&mut pad, shape3, Mul::Real(&gain), Per::Line, threads)?;
    fftc(&mut pad, n3, w, &[1], Dir::Inverse, threads)?;
    for p in 0..b * c {
        let (centre, half) = (sup[p / c].0, fov[p / c] / 2.0);
        let src = &pad[(p * n3 + h) * w..][..h * w];
        for y in 0..h {
            let d = y as f32 - centre;
            let keep = if d >= -half && d < half { 1.0 } else { 0.0 };
            let (row, at) = (&src[y * w..][..w], p * h * w + y * w);
            match &mut out {
                DataMut::Complex(z) => {
                    for (o, &v) in z[at..at + w].iter_mut().zip(row) {
                        *o = canon_c(mul_real(v, keep));
                    }
                }
                DataMut::Real(x) => {
                    for (o, &v) in x[at..at + w].iter_mut().zip(row) {
                        *o = canon(mul_real(v, keep).re);
                    }
                }
            }
        }
    }
    Ok(())
}
