//! Real filter weights of the volume operators on the host, `(d, h, w)` in the DFT's order.

use super::Dims;
use crate::core::error::{Error, Result};
use crate::core::scoped_par::try_for_each_owned;
use std::f64::consts::PI;

/// Cycles per unit of sample `k` of an axis of `n` samples spaced `v`.
fn freq(k: usize, n: usize, v: f64) -> f64 {
    let k = if k < n.div_ceil(2) {
        k as f64
    } else {
        k as f64 - n as f64
    };
    k / (n as f64 * v)
}

/// `f([z, y], row)` over every row of a volume, on `threads`.
fn rows<T: Clone + Default + Send>(
    dims: Dims,
    threads: usize,
    f: impl Fn([usize; 2], &mut [T]) + Sync,
) -> Result<Vec<T>> {
    let mut out = vec![T::default(); super::voxels(dims)];
    let plane = dims[1] * dims[2];
    let planes: Vec<_> = out.chunks_mut(plane.max(1)).enumerate().collect();
    try_for_each_owned(planes, threads, |(z, v)| {
        for (y, row) in v.chunks_mut(dims[2].max(1)).enumerate() {
            f([z, y], row);
        }
        Ok::<_, Error>(())
    })?;
    Ok(out)
}

fn each<T: Clone + Default + Send>(
    dims: Dims,
    threads: usize,
    f: impl Fn([usize; 3]) -> T + Sync,
) -> Result<Vec<T>> {
    rows(dims, threads, |[z, y], row| {
        for (x, v) in row.iter_mut().enumerate() {
            *v = f([z, y, x]);
        }
    })
}

/// The real filter of a call. The host builds it below, the device in `sf_kernel`, both from the
/// per-axis tables, to the same bits.
#[derive(Clone, Copy)]
pub enum Kernel {
    /// `-|E|^2`, `|E|^2 = sum_a 2 - 2 cos(2 pi k_a / n_a)`: the periodic Laplacian.
    MinusDifferences,
    /// `-1 / |E|^2` and `1 / |E|^2`, 0 where it vanishes: its pseudo-inverse.
    MinusInverse,
    Inverse,
    /// The dipole kernel `D = 1/3 - (k . b)^2 / |k|^2`, 0 at the origin: gan_mri
    /// `dipole_kernel_centred` with `b` on an axis, here before its centring shift.
    Dipole {
        voxel: [f64; 3],
        b: [f64; 3],
    },
    /// `1 / D`, truncated where `|D| < threshold`: 0, or with `clip` `sign(D) / threshold`.
    Truncated {
        voxel: [f64; 3],
        b: [f64; 3],
        threshold: f64,
        clip: bool,
    },
    /// `D / (D^2 + beta |E|^2)`.
    L2 {
        voxel: [f64; 3],
        b: [f64; 3],
        beta: f64,
    },
}

/// The terms of `|E|^2` of each axis.
pub fn terms(dims: Dims) -> [Vec<f64>; 3] {
    let term = |k: usize, n: usize| 2.0 - 2.0 * (2.0 * PI * k as f64 / n as f64).cos();
    dims.map(|n| (0..n).map(|k| term(k, n)).collect())
}

/// Cycles per unit of every sample of each axis, `voxel` in mm.
pub fn freqs(dims: Dims, voxel: [f64; 3]) -> [Vec<f64>; 3] {
    [0, 1, 2].map(|a| (0..dims[a]).map(|k| freq(k, dims[a], voxel[a])).collect())
}

/// `g(D, k)` at every sample. The row's loop is left to the vectoriser: a call per voxel cost
/// more than the value.
fn dipoles<T: Clone + Default + Send>(
    dims: Dims,
    (voxel, b): ([f64; 3], [f64; 3]),
    threads: usize,
    g: impl Fn(f64, [usize; 3]) -> T + Sync,
) -> Result<Vec<T>> {
    let f = freqs(dims, voxel);
    let value = |k2: f64, along: f64| {
        if k2 > 0.0 {
            1.0 / 3.0 - along * along / k2
        } else {
            0.0
        }
    };
    let at = |k: [usize; 3]| {
        let k = [0, 1, 2].map(|a| f[a][k[a]]);
        let k2 = k.iter().map(|v| v * v).sum();
        value(k2, (0..3).map(|a| k[a] * b[a]).sum())
    };
    // A tilted `b` breaks D(k) = D(-k) on the Nyquist planes of an even axis.
    let tilted = tilted(b);
    rows(dims, threads, |[z, y], row| {
        if tilted {
            for (x, v) in row.iter_mut().enumerate() {
                let k = [z, y, x];
                let mirror = [0, 1, 2].map(|a| (dims[a] - k[a]) % dims[a]);
                *v = g(0.5 * (at(k) + at(mirror)), k);
            }
            return;
        }
        let (kz, ky) = (f[0][z], f[1][y]);
        let (k2, along) = (kz * kz + ky * ky, kz * b[0] + ky * b[1]);
        for (x, (v, &kx)) in row.iter_mut().zip(&f[2]).enumerate() {
            *v = g(value(k2 + kx * kx, along + kx * b[2]), [z, y, x]);
        }
    })
}

pub fn tilted(b: [f64; 3]) -> bool {
    b.iter().filter(|&&v| v != 0.0).count() > 1
}

/// `D` in f64, `b` a unit vector.
#[cfg(test)]
pub fn dipole(dims: Dims, voxel: [f64; 3], b: [f64; 3], threads: usize) -> Result<Vec<f64>> {
    dipoles(dims, (voxel, b), threads, |d, _| d)
}

/// The filter `kind` as the host's float32 values.
pub fn host(dims: Dims, kind: &Kernel, threads: usize) -> Result<Vec<f32>> {
    let t = terms(dims);
    let e = |k: [usize; 3]| (0..3).map(|a| t[a][k[a]]).sum::<f64>() as f32;
    let recip = |v: f32| if v > 1e-6 { 1.0 / v } else { 0.0 };
    match *kind {
        Kernel::MinusDifferences => each(dims, threads, |k| -e(k)),
        Kernel::MinusInverse => each(dims, threads, |k| -recip(e(k))),
        Kernel::Inverse => each(dims, threads, |k| recip(e(k))),
        Kernel::Dipole { voxel, b } => dipoles(dims, (voxel, b), threads, |d, _| d as f32),
        Kernel::Truncated {
            voxel,
            b,
            threshold,
            clip,
        } => dipoles(dims, (voxel, b), threads, |d, _| {
            if d.abs() >= threshold {
                (1.0 / d) as f32
            } else if clip && d != 0.0 {
                (d.signum() / threshold) as f32
            } else {
                0.0
            }
        }),
        Kernel::L2 { voxel, b, beta } => dipoles(dims, (voxel, b), threads, |dk, k| {
            let den = dk * dk + beta * f64::from(e(k));
            if den > 0.0 { (dk / den) as f32 } else { 0.0 }
        }),
    }
}
