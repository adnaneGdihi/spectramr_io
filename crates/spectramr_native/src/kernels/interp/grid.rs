//! Image grids and point maps in ITK's arithmetic order (SimpleITK 2.5 / ITK 5.4).
//!
//! A [`Grid`] is a SimpleITK image geometry in LPS: index `(i, j, k)` addresses element
//! `[i][j][k]` of a C-contiguous `(X, Y, Z)` array (torchio's `(W, H, D)` channel), so ITK's
//! fastest index `i` is the array's slowest axis. Index to point:
//! `p[r] = o[r]; p[r] += M[r][c] * idx[c]` for `c = 0, 1, 2` with `M = D diag(s)`
//! (`ImageBase::TransformIndexToPhysicalPoint`); point to continuous index:
//! `ci[r] = sum_c P[r][c] (p[c] - o[c])` with `P = M^-1` (`TransformPhysicalPointToContinuousIndex`).
//! ITK inverts `M` with vnl's SVD; here `P` is exact for a signed-permutation direction (every
//! axis-aligned grid, including torchio's LPS flip) and a cofactor inverse otherwise, which can
//! differ from vnl's by an ulp (oblique grids are allclose, not bitwise).

use super::super::super::core::error::{Error, Result};
use super::super::super::core::shape;

pub type M3 = [[f64; 3]; 3];

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Grid {
    pub size: [usize; 3],
    pub origin: [f64; 3],
    pub spacing: [f64; 3],
    pub direction: M3,
}

/// `p -> m p + offset` (`MatrixOffsetTransformBase::TransformPoint`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PointMap {
    pub m: M3,
    pub offset: [f64; 3],
}

impl PointMap {
    #[inline]
    pub fn apply(&self, p: [f64; 3]) -> [f64; 3] {
        let mut q = [0.0; 3];
        for (r, qr) in q.iter_mut().enumerate() {
            let mut s = 0.0;
            for c in 0..3 {
                s += self.m[r][c] * p[c];
            }
            *qr = s + self.offset[r];
        }
        q
    }
}

/// A grid's two maps, precomputed.
#[derive(Clone, Copy, Debug)]
pub struct Maps {
    pub origin: [f64; 3],
    pub to_point: M3,
    pub to_index: M3,
    pub size: [usize; 3],
}

impl Grid {
    pub fn len(&self) -> Option<usize> {
        shape::count(&self.size)
    }
    pub fn is_empty(&self) -> bool {
        self.size.contains(&0)
    }

    pub fn maps(&self) -> Result<Maps> {
        if !self.spacing.iter().all(|s| s.is_finite() && *s > 0.0) {
            return Err(Error::Value(format!(
                "spacing {:?} must be finite and positive",
                self.spacing
            )));
        }
        if !self
            .origin
            .iter()
            .chain(self.direction.iter().flatten())
            .all(|v| v.is_finite())
        {
            return Err(Error::Value("origin and direction must be finite".into()));
        }
        let mut m = [[0.0; 3]; 3];
        for (r, row) in m.iter_mut().enumerate() {
            for (c, v) in row.iter_mut().enumerate() {
                *v = self.direction[r][c] * self.spacing[c];
            }
        }
        Ok(Maps {
            origin: self.origin,
            to_point: m,
            to_index: inverse(&m)?,
            size: self.size,
        })
    }
}

impl Maps {
    #[inline]
    pub fn point(&self, idx: [f64; 3]) -> [f64; 3] {
        let mut p = self.origin;
        for (r, pr) in p.iter_mut().enumerate() {
            for c in 0..3 {
                *pr += self.to_point[r][c] * idx[c];
            }
        }
        p
    }

    #[inline]
    pub fn cindex(&self, p: [f64; 3]) -> [f64; 3] {
        let v = [
            p[0] - self.origin[0],
            p[1] - self.origin[1],
            p[2] - self.origin[2],
        ];
        let mut ci = [0.0; 3];
        for (r, cr) in ci.iter_mut().enumerate() {
            let mut s = 0.0;
            for c in 0..3 {
                s += self.to_index[r][c] * v[c];
            }
            *cr = s;
        }
        ci
    }

    /// `IsInsideBuffer`: every coordinate in `[-0.5, n - 0.5)` (false for NaN).
    #[inline]
    pub fn inside(&self, ci: [f64; 3]) -> bool {
        (0..3).all(|a| ci[a] >= -0.5 && ci[a] < self.size[a] as f64 - 0.5)
    }
}

/// `M^-1`: exact reciprocals for a signed-permutation pattern, else the cofactor formula.
pub fn inverse(m: &M3) -> Result<M3> {
    let nonzero = |r: usize| (0..3).filter(|&c| m[r][c] != 0.0).collect::<Vec<_>>();
    let mut perm = [usize::MAX; 3];
    let mut is_perm = true;
    for (r, p) in perm.iter_mut().enumerate() {
        let nz = nonzero(r);
        if nz.len() == 1 {
            *p = nz[0];
        } else {
            is_perm = false;
        }
    }
    if is_perm && perm[0] != perm[1] && perm[1] != perm[2] && perm[0] != perm[2] {
        let mut inv = [[0.0; 3]; 3];
        for (r, &c) in perm.iter().enumerate() {
            inv[c][r] = 1.0 / m[r][c];
        }
        return Ok(inv);
    }
    let cof =
        |r0: usize, r1: usize, c0: usize, c1: usize| m[r0][c0] * m[r1][c1] - m[r0][c1] * m[r1][c0];
    let det = m[0][0] * cof(1, 2, 1, 2) - m[0][1] * cof(1, 2, 0, 2) + m[0][2] * cof(1, 2, 0, 1);
    if det == 0.0 || !det.is_finite() {
        return Err(Error::Value("Singular matrix. Determinant is 0.".into()));
    }
    Ok([
        [
            cof(1, 2, 1, 2) / det,
            -cof(0, 2, 1, 2) / det,
            cof(0, 1, 1, 2) / det,
        ],
        [
            -cof(1, 2, 0, 2) / det,
            cof(0, 2, 0, 2) / det,
            -cof(0, 1, 0, 2) / det,
        ],
        [
            cof(1, 2, 0, 1) / det,
            -cof(0, 2, 0, 1) / det,
            cof(0, 1, 0, 1) / det,
        ],
    ])
}

/// ITK's x86-64 SSE2 rounding: `round_half_even(v)` as an integer.
#[inline]
fn even(v: f64) -> i64 {
    v.round_ties_even() as i64
}

/// `Math::Floor<long>` on x86-64: `round_even(2x - 0.5) >> 1`.
#[inline]
pub fn itk_floor(x: f64) -> i64 {
    even(2.0 * x - 0.5) >> 1
}

/// `Math::RoundHalfIntegerUp<long>` on x86-64: `round_even(2x + 0.5) >> 1`.
#[inline]
pub fn itk_round(x: f64) -> i64 {
    even(2.0 * x + 0.5) >> 1
}

/// The output-to-input map of `data/volumes/affine.py::PointMap` (centre `c` in LPS):
/// `Composite([Scale(s, c), Euler(rad, t, c)]).GetInverse()`, i.e. `q = E^-1(S^-1(p))` with
/// `E(p) = R (p - c) + c + t`, `R = Rz Rx Ry` (ITK `Euler3DTransform`, ZXY), `S(p) = s (p - c) + c`.
/// Angles in radians and translation already in LPS. Composed in float64 here, so allclose
/// (about 1e-15 relative) to ITK's chain of vnl-inverted transforms rather than bitwise.
pub fn affine_py_inverse(
    scales: [f64; 3],
    radians: [f64; 3],
    translation: [f64; 3],
    c: [f64; 3],
) -> PointMap {
    let r = euler_zxy(radians);
    // q = R^T ((p - c) / s - t) + c  =  A p + (c - R^T t - A c),  A = R^T diag(1/s).
    let mut a = [[0.0; 3]; 3];
    for (i, row) in a.iter_mut().enumerate() {
        for (j, v) in row.iter_mut().enumerate() {
            *v = r[j][i] / scales[j];
        }
    }
    let mut offset = [0.0; 3];
    for (i, o) in offset.iter_mut().enumerate() {
        let rt_t: f64 = (0..3).map(|j| r[j][i] * translation[j]).sum();
        let a_c: f64 = (0..3).map(|j| a[i][j] * c[j]).sum();
        *o = c[i] - rt_t - a_c;
    }
    PointMap { m: a, offset }
}

/// The input-to-output map the same chain describes, `q = S(E(p)) = s (R (p - c) + t) + c`: the
/// map `Affine(invert_transform=True)` resamples through (ITK inverts the inverse; allclose).
pub fn affine_py_forward(
    scales: [f64; 3],
    radians: [f64; 3],
    translation: [f64; 3],
    c: [f64; 3],
) -> PointMap {
    let r = euler_zxy(radians);
    let mut m = [[0.0; 3]; 3];
    for (i, row) in m.iter_mut().enumerate() {
        for (j, v) in row.iter_mut().enumerate() {
            *v = scales[i] * r[i][j];
        }
    }
    let mut offset = [0.0; 3];
    for (i, o) in offset.iter_mut().enumerate() {
        let m_c: f64 = (0..3).map(|j| m[i][j] * c[j]).sum();
        *o = scales[i] * translation[i] + c[i] - m_c;
    }
    PointMap { m, offset }
}

/// ITK `Euler3DTransform`'s rotation, `Rz Rx Ry`.
fn euler_zxy(radians: [f64; 3]) -> M3 {
    let (sx, cx) = radians[0].sin_cos();
    let (sy, cy) = radians[1].sin_cos();
    let (sz, cz) = radians[2].sin_cos();
    let rx = [[1.0, 0.0, 0.0], [0.0, cx, -sx], [0.0, sx, cx]];
    let ry = [[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]];
    let rz = [[cz, -sz, 0.0], [sz, cz, 0.0], [0.0, 0.0, 1.0]];
    mul(&mul(&rz, &rx), &ry)
}

fn mul(a: &M3, b: &M3) -> M3 {
    let mut o = [[0.0; 3]; 3];
    for (i, row) in o.iter_mut().enumerate() {
        for (j, v) in row.iter_mut().enumerate() {
            *v = (0..3).map(|k| a[i][k] * b[k][j]).sum();
        }
    }
    o
}
