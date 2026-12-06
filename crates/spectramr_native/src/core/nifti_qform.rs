//! nibabel's `Nifti1Header.set_qform` geometry from a 4x4 affine: zooms are the column norms
//! (summed in numpy's row order), `qfac` the sign of `det(R)`, the rotation the orthogonal polar
//! factor of `R` and the quaternion with `w >= 0`. nibabel takes the polar factor by LAPACK SVD
//! and the quaternion by `eigh` (`mat2quat`); here they are LINPACK's SVD (`kernels::interp::svd`)
//! and Shepperd's formula, equal in exact arithmetic. The values agree to a few f64 ulps, so after
//! the f32 store the bytes usually match; a 180-degree rotation (`w = 0`) may come out with the
//! opposite overall sign, which is the same rotation. Pinned in `nifti_writer_tests.rs`.

use super::super::kernels::interp::svd;
use super::error::{Error, Result};

pub use super::geometry::Affine;
type M3 = [[f64; 3]; 3];

/// `(zooms, qfac, quaternion b c d, offset)` as `set_qform` stores them.
pub struct QForm {
    pub zooms: [f64; 3],
    pub qfac: f64,
    pub bcd: [f64; 3],
    pub offset: [f64; 3],
}

fn det(m: &M3) -> f64 {
    m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1])
        - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
        + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0])
}

/// `(w, x, y, z)` of a proper rotation, `w >= 0` (nibabel's `mat2quat` convention).
fn quaternion(m: &M3) -> [f64; 4] {
    let t = m[0][0] + m[1][1] + m[2][2];
    let q = if t > 0.0 {
        let s = (t + 1.0).sqrt() * 2.0;
        [
            s / 4.0,
            (m[2][1] - m[1][2]) / s,
            (m[0][2] - m[2][0]) / s,
            (m[1][0] - m[0][1]) / s,
        ]
    } else if m[0][0] > m[1][1] && m[0][0] > m[2][2] {
        let s = (1.0 + m[0][0] - m[1][1] - m[2][2]).sqrt() * 2.0;
        [
            (m[2][1] - m[1][2]) / s,
            s / 4.0,
            (m[0][1] + m[1][0]) / s,
            (m[0][2] + m[2][0]) / s,
        ]
    } else if m[1][1] > m[2][2] {
        let s = (1.0 + m[1][1] - m[0][0] - m[2][2]).sqrt() * 2.0;
        [
            (m[0][2] - m[2][0]) / s,
            (m[0][1] + m[1][0]) / s,
            s / 4.0,
            (m[1][2] + m[2][1]) / s,
        ]
    } else {
        let s = (1.0 + m[2][2] - m[0][0] - m[1][1]).sqrt() * 2.0;
        [
            (m[1][0] - m[0][1]) / s,
            (m[0][2] + m[2][0]) / s,
            (m[1][2] + m[2][1]) / s,
            s / 4.0,
        ]
    };
    if q[0] < 0.0 { q.map(|v| -v) } else { q }
}

/// `set_qform(affine)`; raises where nibabel's SVD cannot decompose (a zero or non-finite column).
pub fn qform(a: &Affine) -> Result<QForm> {
    let mut zooms = [0.0; 3];
    for (j, z) in zooms.iter_mut().enumerate() {
        *z = (a[0][j] * a[0][j] + a[1][j] * a[1][j] + a[2][j] * a[2][j]).sqrt();
    }
    let mut r = [[0.0; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            r[i][j] = a[i][j] / zooms[j];
        }
    }
    let finite = r.iter().flatten().all(|v| v.is_finite());
    if !finite || det(&r) == 0.0 {
        return Err(Error::Value(format!("Could not decompose affine:\n{a:?}")));
    }
    let qfac = if det(&r) > 0.0 { 1.0 } else { -1.0 };
    if qfac < 0.0 {
        r.iter_mut().for_each(|row| row[2] = -row[2]);
    }
    let q = quaternion(&svd::polar(&r)?);
    Ok(QForm {
        zooms,
        qfac,
        bcd: [q[1], q[2], q[3]],
        offset: [a[0][3], a[1][3], a[2][3]],
    })
}
