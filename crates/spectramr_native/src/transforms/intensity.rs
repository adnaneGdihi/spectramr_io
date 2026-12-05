//! Intensity operations of `data/volumes/{intensity,noise}.py` on float32 / float64 volumes.
//!
//! Each reproduces the owner's rounding sequence: `znorm` is `(x - mean) / std` in the dtype (two
//! roundings, as torch's in-place `-=` then `/=`) with the statistics from `kernels::math::reduce`
//! (float64 accumulation, unbiased std); `gamma` is `sign(x) * |x|^g` when the channel holds a
//! negative value, else `x^g`, per channel, with torch's `pow` fast paths; `add_noise` is
//! `x + (z * std + mean)` with `z` a float32 Philox normal drawn in place; `bias_field` evaluates the polynomial in
//! float64 in numpy's term order, then `exp`, then rounds to float32.
//! Parallel over `CHUNK`-element pieces on scoped threads; each output element depends on its own
//! inputs only, so results do not depend on the thread count. Peak memory: the output, plus the
//! masked values for a masked `znorm` and the `X * Y * Z` float64 field for `bias_field`.

use super::super::core::error::{Error, Result};
use super::super::core::scoped_par;
use super::super::kernels::math::Real;
use super::super::kernels::math::elementwise::{CHUNK, Unary, sign, unary_threads};
use super::super::kernels::math::reduce::{self, Ddof};
use super::super::rng::Stream;

fn same(a: usize, b: usize, what: &str) -> Result<()> {
    if a != b {
        return Err(Error::Value(format!("{what}: {a} elements against {b}")));
    }
    Ok(())
}

/// `out[i] = f(i, x[i])` over pieces of `CHUNK` elements.
fn map_indexed<T: Real>(
    x: &[T],
    out: &mut [T],
    threads: usize,
    f: impl Fn(usize, T) -> T + Sync,
) -> Result<()> {
    same(x.len(), out.len(), "output")?;
    // Below the threshold a call runs inline: starting threads costs more than the work.
    let threads = if std::mem::size_of_val(out) < scoped_par::PAR_MIN_BYTES {
        1
    } else {
        threads
    };
    scoped_par::try_for_each_run(out, CHUNK, threads, |first, run| -> Result<()> {
        let base = first * CHUNK;
        for (k, o) in run.iter_mut().enumerate() {
            *o = f(base + k, x[base + k]);
        }
        Ok(())
    })
}

/// Mean and unbiased std of `x`, or of the elements where `mask` is non-zero.
pub fn masked_stats<T: Real>(x: &[T], mask: Option<&[u8]>, threads: usize) -> Result<(T, T)> {
    match mask {
        None => Ok((
            reduce::mean(x, threads)?,
            reduce::std(x, Ddof::Unbiased, threads)?,
        )),
        Some(m) => {
            same(x.len(), m.len(), "mask")?;
            let values: Vec<T> = x
                .iter()
                .zip(m)
                .filter(|(_, k)| **k != 0)
                .map(|(v, _)| *v)
                .collect();
            Ok((
                reduce::mean(&values, threads)?,
                reduce::std(&values, Ddof::Unbiased, threads)?,
            ))
        }
    }
}

/// `(x - mean) / std`; `Ok(false)` (out untouched) when the std is exactly zero.
pub fn znorm<T: Real>(x: &[T], mask: Option<&[u8]>, out: &mut [T], threads: usize) -> Result<bool> {
    let (mean, std) = masked_stats(x, mask, threads)?;
    if std == T::ZERO {
        return Ok(false);
    }
    map_indexed(x, out, threads, |_, v| (v - mean) / std)?;
    Ok(true)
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
    same(x.len(), out.len(), "output")?;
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
            unary_threads(Unary::Pow { p: g }, &abs, os, threads)?;
            for (o, &v) in os.iter_mut().zip(xs) {
                *o = sign(v) * *o;
            }
        } else {
            unary_threads(Unary::Pow { p: g }, xs, os, threads)?;
        }
        if invert {
            for (o, &v) in os.iter_mut().zip(xs) {
                *o = v * *o;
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
    same(x.len(), out.len(), "output")?;
    let threads = if std::mem::size_of_val(out) < scoped_par::PAR_MIN_BYTES {
        1
    } else {
        threads
    };
    scoped_par::try_for_each_run(out, CHUNK, threads, |first, run| -> Result<()> {
        let mut z = vec![0f32; run.len().min(CHUNK)];
        for (k, o) in run.chunks_mut(CHUNK).enumerate() {
            let (at, len) = (first * CHUNK + k * CHUNK, o.len());
            let z = &mut z[..len];
            noise.fill_normal_f32(at as u64, z)?;
            for ((o, &v), &z) in o.iter_mut().zip(&x[at..at + len]).zip(z.iter()) {
                let n = z * std + mean;
                *o = v + T::from_f64(f64::from(if negate { -n } else { n }));
            }
        }
        Ok(())
    })
}

/// numpy's `float64 ** k` for a small integer `k`: its fast paths for 0, 1 and 2, else `pow`.
fn npow(v: f64, k: usize) -> f64 {
    match k {
        0 => 1.0,
        1 => v,
        2 => v * v,
        _ => v.powf(k as f64),
    }
}

/// The multiplicative field of `BiasField.generate_bias_field` over `(X, Y, Z)`, as float32.
pub fn bias_field(
    spatial: [usize; 3],
    order: usize,
    coefficients: &[f64],
    invert: bool,
) -> Result<Vec<f32>> {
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
    let [nx, ny, nz] = spatial;
    let mut field = vec![0f64; nx * ny * nz];
    let mut i = 0;
    for xo in 0..=order {
        for yo in 0..=order - xo {
            for zo in 0..=order - xo - yo {
                let c = coefficients[i];
                let xp: Vec<f64> = axes[0].iter().map(|&v| c * npow(v, xo)).collect();
                let yp: Vec<f64> = axes[1].iter().map(|&v| npow(v, yo)).collect();
                let zp: Vec<f64> = axes[2].iter().map(|&v| npow(v, zo)).collect();
                for (a, &xv) in xp.iter().enumerate() {
                    for (b, &yv) in yp.iter().enumerate() {
                        let row = &mut field[(a * ny + b) * nz..(a * ny + b + 1) * nz];
                        for (f, &zv) in row.iter_mut().zip(&zp) {
                            *f += xv * yv * zv;
                        }
                    }
                }
                i += 1;
            }
        }
    }
    Ok(field
        .iter()
        .map(|&v| {
            let e = v.exp() as f32;
            if invert { 1.0 / e } else { e }
        })
        .collect())
}

/// `x * field`, the `(X, Y, Z)` field broadcast over the channels.
pub fn multiply_field<T: Real>(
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
    let n = field.len();
    map_indexed(x, out, threads, |i, v| {
        v * T::from_f64(f64::from(field[i % n]))
    })
}
