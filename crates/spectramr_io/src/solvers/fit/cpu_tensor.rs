//! [`Tensor`] on host slices; `fit_tensor.cu` holds the same arithmetic.

use super::super::space::C32;
use super::super::space_cpu::{CpuSpace, same};
use super::jobs::Tensor;
use crate::core::error::Result;
use multiversion::multiversion;

/// Cyclic Jacobi of a symmetric `3 x 3`: `a` ends diagonal, the columns of `v` its vectors.
#[inline(always)]
fn jacobi(a: &mut [[f64; 3]; 3], v: &mut [[f64; 3]; 3]) {
    *v = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    for _ in 0..8 {
        for (p, q) in [(0, 1), (0, 2), (1, 2)] {
            if a[p][q] == 0.0 {
                continue;
            }
            let theta = (a[q][q] - a[p][p]) / (2.0 * a[p][q]);
            // A rotation this small changes nothing the float32 maps can hold.
            if theta.abs() > 1e18 {
                continue;
            }
            let t = theta.signum() / (theta.abs() + (theta * theta + 1.0).sqrt());
            let c = 1.0 / (t * t + 1.0).sqrt();
            let s = t * c;
            for row in a.iter_mut().chain(v.iter_mut()) {
                (row[p], row[q]) = (c * row[p] - s * row[q], s * row[p] + c * row[q]);
            }
            for k in 0..3 {
                (a[p][k], a[q][k]) = (c * a[p][k] - s * a[q][k], s * a[p][k] + c * a[q][k]);
            }
        }
    }
}

#[multiversion(targets("x86_64+avx512f+avx512vl", "x86_64+avx2+fma"))]
fn voxel<F: Fn(usize) -> C32>(floor: f64, sample: F, out: &mut [C32]) {
    let c: [f64; Tensor::FROM] = std::array::from_fn(|k| f64::from(sample(k).re));
    let real = |v: f64| C32::new(v as f32, 0.0);
    out.fill(C32::new(f32::NAN, f32::NAN));
    out[Tensor::PLANES - 1] = C32::default();
    if !c[..8].iter().all(|v| v.is_finite()) {
        return;
    }
    let [xx, yy, zz, xy, xz, yz] = [c[1], c[2], c[3], c[4], c[5], c[6]];
    let mut a = [[xx, xy, xz], [xy, yy, yz], [xz, yz, zz]];
    let mut v = [[0.0; 3]; 3];
    jacobi(&mut a, &mut v);
    let mut order = [0, 1, 2];
    order.sort_by(|&i, &j| a[j][j].total_cmp(&a[i][i]));
    let l = order.map(|i| a[i][i]);
    let md = (l[0] + l[1] + l[2]) / 3.0;
    let size = l.iter().map(|l| l * l).sum::<f64>();
    let spread = l.iter().map(|l| (l - md).powi(2)).sum::<f64>();
    // Rounding noise about no diffusion has no anisotropy.
    let fa = if size > floor {
        (1.5 * spread / size).sqrt()
    } else {
        0.0
    };
    let mut direction = v.map(|row| row[order[0]]);
    // The sign that makes the first component which is not rounding positive.
    let lead = direction.iter().find(|d| d.abs() > 1e-6).copied();
    if lead.is_some_and(|d| d < 0.0) {
        direction = direction.map(|d| -d);
    }
    let maps = [md, fa, l[0], 0.5 * (l[1] + l[2]), l[0], l[1], l[2]];
    let rest = [xx, yy, zz, xy, xz, yz, c[0].exp(), c[7]];
    for (o, v) in out
        .iter_mut()
        .zip(maps.into_iter().chain(direction).chain(rest))
    {
        *o = real(v);
    }
    // An eigenvalue within rounding of zero is not negative.
    if c[8] == 1.0 && l[2] >= -floor.sqrt() {
        out[Tensor::PLANES - 1] = real(1.0);
    } else {
        out[..Tensor::PLANES - 1].fill(C32::new(f32::NAN, f32::NAN));
    }
}

pub fn run(s: &CpuSpace, job: &Tensor, c: &[C32], out: &mut [C32]) -> Result<()> {
    let n = s.per_item(c.len())?;
    let hw = job.h_w;
    same("coefficients", n, Tensor::FROM * hw)?;
    s.pixels((Tensor::PLANES, hw), out, 200, |item, px, v| {
        let planes = &c[item * n..][..n];
        voxel(job.floor, |k| planes[k * hw + px], v);
    })
}
