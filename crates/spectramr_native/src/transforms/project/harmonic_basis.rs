//! The degree blocks of `HarmonicGradientBasis` (`infrastructure/physics/hardware_warp_commutator.py`)
//! built in Rust, so `HardwareUnwarp`'s basis is the same bits on every node. Torch builds it with
//! `torch.linalg.qr` (MKL `dgeqrf`), whose blocking and kernels differ between AVX2 and AVX-512.
//! Here: the owner's `ball_points` by `linspace`'s scalar formula, the gradient of each harmonic
//! polynomial at each point (powers by repeated products, no libm), a Householder QR in LAPACK's
//! sign convention (`dlarfg`: `beta = -sign(alpha) ||x||`, so `R`'s diagonal signs and the basis's
//! orientation are the owner's), and `R^-T C` by forward substitution instead of `inv(R).T @ C`.
//! Householder over modified Gram-Schmidt: only `R` is used, and Householder's `R` is backward
//! stable whatever the conditioning of the gradient matrix, where Gram-Schmidt's loses
//! orthogonality with it. Every sum runs in one fixed order on one thread.
//! The null space `C` stays the owner's SVD: it is a free choice of basis that the artefact's
//! coefficients were fitted in, so only the owner's choice reads them right. It is bitwise the
//! same on AVX2 and AVX-512 up to degree 4 and not above (degree 6 rotates by O(1)), so a block
//! above `MAX_STABLE_DEGREE` is refused here and at plan time.
//! Equivalence: declared value change of float64-ulp order against the owner's MKL basis.
//! Peak memory: the `3 n_points x n_fields` gradient matrix of one block.

use super::super::super::core::error::{Error, Result};

/// Relative size below which a diagonal of `R` counts as zero.
pub const RANK_RTOL: f64 = 1e-10;

/// The largest degree whose owner null space is the same bits on every node.
pub const MAX_STABLE_DEGREE: u32 = 4;

/// A block's degree (the largest total degree of its exponents), refused above
/// `MAX_STABLE_DEGREE`.
pub fn stable_degree(exps: &[[u32; 3]]) -> Result<u32> {
    let degree = (exps.iter())
        .map(|e| e.iter().map(|&x| u64::from(x)).sum::<u64>())
        .max()
        .unwrap_or(0);
    if degree > u64::from(MAX_STABLE_DEGREE) {
        return Err(Error::Value(format!(
            "HardwareUnwarp refuses harmonic degree {degree} (max {MAX_STABLE_DEGREE}): the \
             basis above degree {MAX_STABLE_DEGREE} is not node-stable (the SVD null space \
             differs between AVX2 and AVX-512 nodes), so the artifact's coefficients would be \
             read in another basis; calibrate with max_degree <= {MAX_STABLE_DEGREE}"
        )));
    }
    Ok(degree as u32)
}

/// `monomial_exponents(degree)`: `(a, b, degree - a - b)` for `a` from `degree` down, `b` from
/// `degree - a` down.
pub fn monomial_exponents(degree: u32) -> Vec<[u32; 3]> {
    (0..=degree)
        .rev()
        .flat_map(|a| (0..=degree - a).rev().map(move |b| [a, b, degree - a - b]))
        .collect()
}

/// `ball_points(n, radius)`: the cubic grid of `torch.linspace(-radius, radius, n)` (its scalar
/// formula: `start + step i` below `n / 2`, `end - step (n - 1 - i)` from there), `ij` order, kept
/// where `x^2 + y^2 + z^2 < radius^2`.
pub fn ball_points(n: usize, radius: f64) -> Result<Vec<[f64; 3]>> {
    if n < 2 || !(radius > 0.0 && radius.is_finite()) {
        return Err(Error::Value(
            "n_per_axis must be >= 2 and radius > 0".to_owned(),
        ));
    }
    n.checked_mul(n)
        .and_then(|n2| n2.checked_mul(n))
        .and_then(|n3| n3.checked_mul(3 * 8))
        .filter(|&bytes| bytes <= isize::MAX as usize)
        .ok_or_else(|| Error::Value(format!("ball_points: {n} points per axis overflow")))?;
    let (start, end) = (-radius, radius);
    let step = (end - start) / (n - 1) as f64;
    let axis: Vec<f64> = (0..n)
        .map(|i| {
            if i < n / 2 {
                start + step * i as f64
            } else {
                end - step * (n - 1 - i) as f64
            }
        })
        .collect();
    let r2 = radius * radius;
    let mut out = Vec::new();
    for &x in &axis {
        for &y in &axis {
            for &z in &axis {
                if x * x + y * y + z * z < r2 {
                    out.push([x, y, z]);
                }
            }
        }
    }
    Ok(out)
}

/// `x ** e` by `e` products from 1.0, in order.
fn power(x: f64, e: u32) -> f64 {
    (0..e).fold(1.0, |acc, _| acc * x)
}

/// The gradient matrix `[3 n_points][n_fields]` (row `3 p + axis`) of the polynomials
/// `harmonic @ monomials`, as the owner's `raw.reshape(n_fields, -1).T`.
fn gradients(points: &[[f64; 3]], exps: &[[u32; 3]], harmonic: &[f64]) -> Vec<f64> {
    let (n_mono, n_fields) = (exps.len(), harmonic.len() / exps.len());
    let mut a = vec![0.0; points.len() * 3 * n_fields];
    let mut vals = vec![0.0; n_mono];
    for (p, pt) in points.iter().enumerate() {
        for axis in 0..3 {
            for (v, e) in vals.iter_mut().zip(exps) {
                let mut d = *e;
                d[axis] = d[axis].saturating_sub(1);
                let mono = power(pt[0], d[0]) * power(pt[1], d[1]) * power(pt[2], d[2]);
                *v = mono * f64::from(e[axis]);
            }
            let row = &mut a[(3 * p + axis) * n_fields..(3 * p + axis + 1) * n_fields];
            for (b, out) in row.iter_mut().enumerate() {
                let c = &harmonic[b * n_mono..(b + 1) * n_mono];
                *out = c.iter().zip(&vals).fold(0.0, |s, (c, v)| s + c * v);
            }
        }
    }
    a
}

/// The `n x n` upper triangle `R` (row-major) of the Householder QR of `a` (`m x n`, row-major,
/// `m >= n`), overwritten. Reflector `k`: `dlarfg` on column `k` from row `k`, then applied to
/// columns `k + 1..n`.
pub fn householder_r(a: &mut [f64], m: usize, n: usize) -> Vec<f64> {
    let mut r = vec![0.0; n * n];
    let mut v = vec![0.0; m];
    for k in 0..n {
        let alpha = a[k * n + k];
        let tail = (k + 1..m).fold(0.0, |s, i| s + a[i * n + k] * a[i * n + k]);
        if tail == 0.0 {
            r[k * n + k] = alpha;
            for j in k + 1..n {
                r[k * n + j] = a[k * n + j];
            }
            continue;
        }
        let beta = -(alpha * alpha + tail).sqrt().copysign(alpha);
        let tau = (beta - alpha) / beta;
        let scale = 1.0 / (alpha - beta);
        v[k] = 1.0;
        for i in k + 1..m {
            v[i] = a[i * n + k] * scale;
        }
        r[k * n + k] = beta;
        for j in k + 1..n {
            let w = (k..m).fold(0.0, |s, i| s + v[i] * a[i * n + j]);
            let tw = tau * w;
            for i in k..m {
                a[i * n + j] -= tw * v[i];
            }
            r[k * n + j] = a[k * n + j];
        }
    }
    r
}

/// `inv(R).T @ c` without the inverse: `R^T P = C` by forward substitution, row by row. A
/// diagonal below `RANK_RTOL` of the largest is refused as rank deficiency (the owner's
/// `harmonic_coefficients` rank tolerance), never solved into a huge field.
pub fn solve_rt(r: &[f64], c: &[f64], n: usize) -> Result<Vec<f64>> {
    let n_mono = c.len() / n;
    let mut p = vec![0.0; c.len()];
    let top = (0..n).fold(0.0f64, |t, i| t.max(r[i * n + i].abs()));
    for i in 0..n {
        let d = r[i * n + i];
        let full_rank = d.is_finite() && d.abs() > RANK_RTOL * top;
        if !full_rank {
            return Err(Error::Value(format!(
                "harmonic basis: gradient matrix is rank-deficient at field {i}"
            )));
        }
        for m in 0..n_mono {
            let s = (0..i).fold(c[i * n_mono + m], |s, j| {
                s - r[j * n + i] * p[j * n_mono + m]
            });
            p[i * n_mono + m] = s / d;
        }
    }
    Ok(p)
}

/// One degree block's orthonormalised polynomial coefficients `[n_fields][n_mono]` (row-major),
/// the owner's `r_inv.T @ coeffs`, from the block's exponents and `harmonic_coefficients` rows
/// on `ball_points(n_per_axis, radius)`.
pub fn block_poly(
    n_per_axis: usize,
    radius: f64,
    exps: &[[u32; 3]],
    harmonic: &[f64],
) -> Result<Vec<f64>> {
    if exps.is_empty() || harmonic.is_empty() || !harmonic.len().is_multiple_of(exps.len()) {
        return Err(Error::Value(format!(
            "harmonic basis: {} coefficients for {} monomials",
            harmonic.len(),
            exps.len()
        )));
    }
    stable_degree(exps)?;
    let points = ball_points(n_per_axis, radius)?;
    let n = harmonic.len() / exps.len();
    let m = 3 * points.len();
    if m < n {
        return Err(Error::Value(format!(
            "harmonic basis: {} points cannot span {n} fields",
            points.len()
        )));
    }
    let mut a = gradients(&points, exps, harmonic);
    let r = householder_r(&mut a, m, n);
    solve_rt(&r, harmonic, n)
}

#[cfg(test)]
#[path = "harmonic_basis_tests.rs"]
mod tests;
