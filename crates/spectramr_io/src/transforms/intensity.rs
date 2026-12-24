//! Intensity operations of `data/volumes/{intensity,noise}.py` on float32 / float64 volumes.
//!
//! Each reproduces the owner's rounding sequence: `znorm` is `(x - mean) / std` in the dtype (two
//! roundings, as torch's in-place `-=` then `/=`) with the statistics from `kernels::math::reduce`
//! (float64 accumulation, unbiased std); `gamma` is `sign(x) * |x|^g` when the channel holds a
//! negative value, else `x^g`, per channel, with torch's `pow` fast paths and any other exponent
//! through the gamma owner (`powpos::pow_pos` in float32); `add_noise` is
//! `x + (z * std + mean)` with `z` a float32 Philox normal drawn in place; `bias_field` evaluates the polynomial in
//! float64 in numpy's term order, then `exp`, then rounds to float32.
//! Parallel over `CHUNK`-element pieces on scoped threads; each output element depends on its own
//! inputs only, so results do not depend on the thread count. Peak memory: the output, plus the
//! masked values for a masked `znorm` and the `X * Y * Z` float64 field for `bias_field`.

use super::super::core::error::{Error, Result};
use super::super::core::scoped_par;
use super::super::kernels::math::Real;
use super::super::kernels::math::canon::canon;
use super::super::kernels::math::elem::Elem;
use super::super::kernels::math::elementwise::{
    CHUNK, Unary, mul_field_threads, npow, same_len, sign, try_for_chunks, unary_threads,
};
use super::super::kernels::math::reduce;
use super::super::kernels::norm;
use super::super::rng::Stream;

fn same(a: usize, b: usize, what: &str) -> Result<()> {
    if a != b {
        return Err(Error::Value(format!("{what}: {a} elements against {b}")));
    }
    Ok(())
}

/// `(x - mean) / (std + eps)`; without `eps`, `Ok(false)` (out untouched) when the std is exactly
/// zero. The statistics and the pass are `kernels::norm::zscore`, the one normalization kernel.
pub fn znorm<T: Real>(
    x: &[T],
    mask: Option<&[u8]>,
    eps: Option<f64>,
    out: &mut [T],
    threads: usize,
) -> Result<bool> {
    Ok(norm::zscore(x, mask, eps, out, threads)?.is_some())
}

/// Per-channel gamma; `gammas[c]` for channel `c`. `invert` gives `x * power(x, 1 - g)`.
pub fn gamma<T: Real>(
    x: &[T],
    channels: usize,
    gammas: &[f64],
    invert: bool,
    out: &mut [T],
    threads: usize,
) -> Result<()> {
    same_len(x.len(), out.len())?;
    same(channels, gammas.len(), "gammas per channel")?;
    if channels == 0 || !x.len().is_multiple_of(channels) {
        return Err(Error::Value(format!(
            "{} elements in {channels} channels",
            x.len()
        )));
    }
    let n = x.len() / channels;
    for c in 0..channels {
        let (xs, os) = (&x[c * n..(c + 1) * n], &mut out[c * n..(c + 1) * n]);
        let g = if invert { 1.0 - gammas[c] } else { gammas[c] };
        let negative = !xs.is_empty() && reduce::min(xs, threads)? < T::ZERO;
        if negative {
            let abs: Vec<T> = xs.iter().map(|v| v.abs()).collect();
            unary_threads(Unary::Gamma { p: g }, &abs, os, threads)?;
            for (o, &v) in os.iter_mut().zip(xs) {
                *o = canon(sign(v) * *o);
            }
        } else {
            unary_threads(Unary::Gamma { p: g }, xs, os, threads)?;
        }
        if invert {
            for (o, &v) in os.iter_mut().zip(xs) {
                *o = canon(v * *o);
            }
        }
    }
    Ok(())
}

/// `x + (z * std + mean)` (`negate` subtracts it), `z` the float32 standard normal that `noise`
/// draws at each element's flat index: drawn a chunk at a time, never held whole, and the same for
/// any thread count.
pub fn add_noise<T: Real>(
    x: &[T],
    noise: &Stream,
    mean: f32,
    std: f32,
    negate: bool,
    out: &mut [T],
    threads: usize,
) -> Result<()> {
    same_len(x.len(), out.len())?;
    let threads = scoped_par::threads_for(std::mem::size_of_val(out), threads);
    try_for_chunks(out, threads, |at, o| {
        let mut z = [0f32; CHUNK];
        let (z, len) = (&mut z[..o.len()], o.len());
        noise.fill_normal_f32(at as u64, z)?;
        for ((o, &v), &z) in o.iter_mut().zip(&x[at..at + len]).zip(z.iter()) {
            let n = z * std + mean;
            *o = canon(v + T::from_f64(f64::from(if negate { -n } else { n })));
        }
        Ok(())
    })
}

/// The per-term axis factors of `BiasField.generate_bias_field` over `(X, Y, Z)`: for each
/// monomial in the owner's order, `(c x^i, y^j, z^k)` on the normalised axis coordinates.
pub type BiasTerm = [Vec<f64>; 3];

pub fn bias_terms(
    spatial: [usize; 3],
    order: usize,
    coefficients: &[f64],
) -> Result<Vec<BiasTerm>> {
    let terms = (0..=order)
        .map(|x| (0..=order - x).map(|y| order - x - y + 1).sum::<usize>())
        .sum::<usize>();
    same(coefficients.len(), terms, "coefficients for the order")?;
    let axes = spatial.map(|n| {
        let half = n as f64 / 2.0;
        let mut r: Vec<f64> = (0..n).map(|i| -half + i as f64 + 0.5).collect();
        let max = r.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        if max > 0.0 {
            r.iter_mut().for_each(|v| *v /= max);
        }
        r
    });
    let mut out = Vec::with_capacity(terms);
    let mut i = 0;
    for xo in 0..=order {
        for yo in 0..=order - xo {
            for zo in 0..=order - xo - yo {
                let c = coefficients[i];
                out.push([
                    axes[0].iter().map(|&v| c * npow(v, xo as f64)).collect(),
                    axes[1].iter().map(|&v| npow(v, yo as f64)).collect(),
                    axes[2].iter().map(|&v| npow(v, zo as f64)).collect(),
                ]);
                i += 1;
            }
        }
    }
    Ok(out)
}

/// The multiplicative field of `BiasField.generate_bias_field` over `(X, Y, Z)`, as float32.
pub fn bias_field(
    spatial: [usize; 3],
    order: usize,
    coefficients: &[f64],
    invert: bool,
) -> Result<Vec<f32>> {
    bias_field_threads(spatial, order, coefficients, invert, 1)
}

/// [`bias_field`] on `threads`, one `X` plane at a time: each voxel sums the terms in the
/// owner's order with the owner's products (`(c x^i y^j) z^k`), so the field is bitwise the
/// term-by-term sum over whole volumes it replaces, at any thread count.
pub fn bias_field_threads(
    spatial: [usize; 3],
    order: usize,
    coefficients: &[f64],
    invert: bool,
    threads: usize,
) -> Result<Vec<f32>> {
    let [nx, ny, nz] = spatial;
    let terms = bias_terms(spatial, order, coefficients)?;
    let mut out = vec![0f32; nx * ny * nz];
    let plane = ny * nz;
    let n = scoped_par::threads_for(8 * out.len(), threads);
    scoped_par::try_for_each_run(&mut out, plane.max(1), n, |first, run| -> Result<()> {
        let mut acc = vec![0f64; plane];
        for (k, o) in run.chunks_mut(plane.max(1)).enumerate() {
            let a = first + k;
            acc.fill(0.0);
            for [xp, y, z] in &terms {
                let xv = xp[a];
                if nz == 1 {
                    let zv = z[0];
                    for (f, &yv) in acc.iter_mut().zip(y) {
                        *f += xv * yv * zv;
                    }
                    continue;
                }
                for (row, &yv) in acc.chunks_exact_mut(nz).zip(y) {
                    let xy = xv * yv;
                    for (f, &zv) in row.iter_mut().zip(z) {
                        *f += xy * zv;
                    }
                }
            }
            for (o, &v) in o.iter_mut().zip(&acc) {
                let e = v.exp() as f32;
                *o = if invert { 1.0 / e } else { e };
            }
        }
        Ok(())
    })?;
    Ok(out)
}

/// `x * field`, the `(X, Y, Z)` field broadcast over the channels.
pub fn multiply_field<T: Real + Elem>(
    x: &[T],
    field: &[f32],
    out: &mut [T],
    threads: usize,
) -> Result<()> {
    if field.is_empty() || !x.len().is_multiple_of(field.len()) {
        return Err(Error::Value(format!(
            "field of {} elements for {} voxels",
            field.len(),
            x.len()
        )));
    }
    mul_field_threads(Some(x), field, field.len(), out, threads)
}
