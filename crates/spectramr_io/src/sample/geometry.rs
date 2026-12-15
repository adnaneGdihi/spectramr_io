//! Geometry `data/volumes/image.py::Image` derives from its 4x4 float64 affine: `spacing` (column
//! norms of the 3x3 block), `origin` (translation) and `orientation` (nibabel's `aff2axcodes`).
//! The Python class has no `direction` and no `bounds`; neither is provided here.
//!
//! `spacing` and `origin` are bitwise (numpy's axis-0 sum is `(r0 + r1) + r2`). `orientation` is
//! nibabel's `io_orientation`: the polar factor `R` of the column-normalised 3x3 block (singular
//! values below `s_max * 3 * eps` dropped), then input axes taken strongest first (stable on
//! ties) and each assigned the output axis of its largest |R| entry, that row then zeroed. `R` is
//! computed here by a Jacobi eigendecomposition, not LAPACK's SVD, so the codes match nibabel
//! except where two |R| entries tie to rounding (an exact 45 degree rotation): there both
//! libraries break the tie on rounding noise and may disagree.
//! The crop / pad origin shift is nibabel's `apply_affine(A, v)`; see [`shift`].

use super::super::core::error::{Error, Result};
use super::super::core::geometry::Affine;

pub const IDENTITY: Affine = [
    [1.0, 0.0, 0.0, 0.0],
    [0.0, 1.0, 0.0, 0.0],
    [0.0, 0.0, 1.0, 0.0],
    [0.0, 0.0, 0.0, 1.0],
];

pub fn spacing(a: &Affine) -> [f64; 3] {
    [0, 1, 2].map(|j| ((a[0][j] * a[0][j] + a[1][j] * a[1][j]) + a[2][j] * a[2][j]).sqrt())
}

pub fn origin(a: &Affine) -> [f64; 3] {
    [a[0][3], a[1][3], a[2][3]]
}

/// `apply_affine(a, v)` for one integer point: `v @ a[:3, :3].T + a[:3, 3]`.
/// The FMA order is OpenBLAS's 3-wide dot product in numpy's `pts @ rzs.T`, found by search and
/// bitwise on 1,800 random elements; `mul_add` is a correctly rounded FMA on every target.
pub fn apply(a: &Affine, v: [i64; 3]) -> [f64; 3] {
    apply_point(a, v.map(|x| x as f64))
}

/// [`apply`] for one real point (`image_center`'s half-integer centre index).
pub fn apply_point(a: &Affine, p: [f64; 3]) -> [f64; 3] {
    [0, 1, 2].map(|i| p[2].mul_add(a[i][2], p[0].mul_add(a[i][0], p[1] * a[i][1])) + a[i][3])
}

/// The affine with its origin moved to voxel `v` (crop: `v = ini`; pad: `v = -pad_ini`), as
/// `patching.py` does: `affine[:3, 3] = apply_affine(affine, v)`.
pub fn shift(a: &Affine, v: [i64; 3]) -> Affine {
    let t = apply(a, v);
    let mut out = *a;
    for i in 0..3 {
        out[i][3] = t[i];
    }
    out
}

/// Symmetric 3x3 eigendecomposition by cyclic Jacobi: eigenvalues and eigenvectors (columns).
/// Stops only at an exactly zero off-diagonal and takes `theta.signum()`; `core::orientation`'s
/// `jacobi_tol` stops at a 1e-300 squared off-diagonal sum and takes +1 at `theta = -0.0`.
#[allow(clippy::needless_range_loop)]
fn jacobi_exact_zero(mut m: [[f64; 3]; 3]) -> ([f64; 3], [[f64; 3]; 3]) {
    let mut v = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    for _ in 0..64 {
        let off = m[0][1].abs() + m[0][2].abs() + m[1][2].abs();
        if off == 0.0 {
            break;
        }
        for (p, q) in [(0, 1), (0, 2), (1, 2)] {
            if m[p][q] == 0.0 {
                continue;
            }
            let theta = (m[q][q] - m[p][p]) / (2.0 * m[p][q]);
            let t = theta.signum() / (theta.abs() + (theta * theta + 1.0).sqrt());
            let c = 1.0 / (t * t + 1.0).sqrt();
            let s = t * c;
            for k in 0..3 {
                let (mkp, mkq) = (m[k][p], m[k][q]);
                m[k][p] = c * mkp - s * mkq;
                m[k][q] = s * mkp + c * mkq;
            }
            for k in 0..3 {
                let (mpk, mqk) = (m[p][k], m[q][k]);
                m[p][k] = c * mpk - s * mqk;
                m[q][k] = s * mpk + c * mqk;
            }
            for row in v.iter_mut() {
                let (vp, vq) = (row[p], row[q]);
                row[p] = c * vp - s * vq;
                row[q] = s * vp + c * vq;
            }
        }
    }
    ([m[0][0], m[1][1], m[2][2]], v)
}

/// The polar factor of `rs` restricted to its numerical rank (nibabel's `P[:, keep] @ Qs[keep]`).
/// Not `kernels::svd::polar`: that needs a nonsingular matrix; orientation labels need this rank cut.
fn polar_rank_cut(rs: [[f64; 3]; 3]) -> [[f64; 3]; 3] {
    let mut g = [[0.0; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            g[i][j] = (0..3).map(|k| rs[k][i] * rs[k][j]).sum();
        }
    }
    let (lam, v) = jacobi_exact_zero(g);
    let s = lam.map(|l| l.max(0.0).sqrt());
    let tol = s.iter().copied().fold(0.0, f64::max) * 3.0 * f64::EPSILON;
    let mut r = [[0.0; 3]; 3];
    for k in 0..3 {
        if s[k] <= tol {
            continue;
        }
        // u_k = rs v_k / s_k; R += u_k v_k^T
        let u: [f64; 3] = [0, 1, 2].map(|i| (0..3).map(|j| rs[i][j] * v[j][k]).sum::<f64>() / s[k]);
        for i in 0..3 {
            for j in 0..3 {
                r[i][j] += u[i] * v[j][k];
            }
        }
    }
    r
}

/// nibabel's `aff2axcodes` with RAS labels; `None` for a dropped axis.
pub fn orientation(a: &Affine) -> Result<[Option<char>; 3]> {
    if a.iter().flatten().any(|v| !v.is_finite()) {
        return Err(Error::Value("affine holds a non-finite value".into()));
    }
    let mut rs = [[0.0; 3]; 3];
    for j in 0..3 {
        let z = ((a[0][j] * a[0][j] + a[1][j] * a[1][j]) + a[2][j] * a[2][j]).sqrt();
        let z = if z == 0.0 { 1.0 } else { z };
        for i in 0..3 {
            rs[i][j] = a[i][j] / z;
        }
    }
    let mut r = polar_rank_cut(rs);
    let strength = [0, 1, 2].map(|j| (0..3).map(|i| r[i][j] * r[i][j]).fold(0.0, f64::max));
    let mut order = [0usize, 1, 2];
    order.sort_by(|&x, &y| strength[y].total_cmp(&strength[x])); // stable: ties keep axis order
    let labels = [('L', 'R'), ('P', 'A'), ('I', 'S')];
    let mut out = [None; 3];
    for &j in &order {
        let col = [r[0][j], r[1][j], r[2][j]];
        if col.iter().all(|v| v.abs() <= 1e-8) {
            continue; // np.allclose(col, 0)
        }
        let mut best = 0;
        for i in 1..3 {
            if col[i].abs() > col[best].abs() {
                best = i;
            }
        }
        out[j] = Some(if col[best] < 0.0 {
            labels[best].0
        } else {
            labels[best].1
        });
        r[best] = [0.0; 3];
    }
    Ok(out)
}

/// `"".join(orientation)`; a dropped axis raises as Python's join on `None` does (`TypeError`).
pub fn orientation_str(a: &Affine) -> Result<String> {
    orientation(a)?
        .iter()
        .map(|c| c.ok_or_else(|| Error::Type("an axis of the affine has no orientation".into())))
        .collect()
}
