//! Real filter weights of the volume operators on the host, `(d, h, w)` in the DFT's order.

use super::Dims;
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

fn each(dims: Dims, f: impl Fn([usize; 3]) -> f64) -> Vec<f32> {
    let mut out = Vec::with_capacity(super::voxels(dims));
    for z in 0..dims[0] {
        for y in 0..dims[1] {
            for x in 0..dims[2] {
                out.push(f([z, y, x]) as f32);
            }
        }
    }
    out
}

/// The dipole kernel `1/3 - (k . b)^2 / |k|^2`, 0 at the origin: gan_mri `dipole_kernel_centred`
/// with `b` on an axis, here before its centring shift. `voxel` in mm, `b` a unit vector.
pub fn dipole(dims: Dims, voxel: [f64; 3], b: [f64; 3]) -> Vec<f64> {
    let at = |k: [usize; 3]| {
        let k = [0, 1, 2].map(|a| freq(k[a], dims[a], voxel[a]));
        let k2: f64 = k.iter().map(|v| v * v).sum();
        let along: f64 = (0..3).map(|a| k[a] * b[a]).sum();
        if k2 > 0.0 {
            1.0 / 3.0 - along * along / k2
        } else {
            0.0
        }
    };
    let mut out = Vec::with_capacity(super::voxels(dims));
    for z in 0..dims[0] {
        for y in 0..dims[1] {
            for x in 0..dims[2] {
                let k = [z, y, x];
                // A tilted `b` breaks D(k) = D(-k) on the Nyquist planes of an even axis.
                let mirror = [0, 1, 2].map(|a| (dims[a] - k[a]) % dims[a]);
                out.push(0.5 * (at(k) + at(mirror)));
            }
        }
    }
    out
}

/// `|E|^2 = sum_a 2 - 2 cos(2 pi k_a / n_a)`, the squared forward differences, periodic.
pub fn differences(dims: Dims) -> Vec<f32> {
    each(dims, |k| {
        (0..3)
            .map(|a| 2.0 - 2.0 * (2.0 * PI * k[a] as f64 / dims[a] as f64).cos())
            .sum()
    })
}

/// `1 / |E|^2`, 0 where it vanishes: the pseudo-inverse of the Laplacian's negative.
pub fn inverse_differences(dims: Dims) -> Vec<f32> {
    let mut e = differences(dims);
    e.iter_mut()
        .for_each(|v| *v = if *v > 1e-6 { 1.0 / *v } else { 0.0 });
    e
}
