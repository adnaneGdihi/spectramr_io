//! Volume geometry: the affine of a volume in a named physical frame. Column `k` is the physical
//! vector of index axis `k` with the spacing folded in; the last column is the origin (voxel 0).
//! LPS is the frame ITK and MetaIO write (checked against SimpleITK 2.5.8); NRRD
//! `left-posterior-superior` is LPS, `right-anterior-superior` is RAS (x and y negated).

use super::reader::{Attr, f64_array};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Frame {
    Lps,
    Ras,
}

impl Frame {
    pub fn name(self) -> &'static str {
        match self {
            Frame::Lps => "LPS",
            Frame::Ras => "RAS",
        }
    }
}

pub type Affine = [[f64; 4]; 4];

/// `cols[k]` is the physical vector of index axis `k`; `origin` is the position of voxel 0.
pub fn affine(cols: [[f64; 3]; 3], origin: [f64; 3]) -> Affine {
    let mut m = [[0.0; 4]; 4];
    for (k, c) in cols.iter().enumerate() {
        for (i, v) in c.iter().enumerate() {
            m[i][k] = *v;
        }
    }
    for (i, o) in origin.iter().enumerate() {
        m[i][3] = *o;
    }
    m[3][3] = 1.0;
    m
}

pub fn affine_attr(m: &Affine) -> Attr {
    f64_array(&[4, 4], m.iter().flatten().copied())
}

/// `np.allclose(a, b)`: `|a - b| <= 1e-8 + 1e-5 * |b|` everywhere.
pub fn allclose(a: &Affine, b: &Affine) -> bool {
    a.iter()
        .flatten()
        .zip(b.iter().flatten())
        .all(|(x, y)| (x - y).abs() <= 1e-8 + 1e-5 * y.abs())
}

/// The determinant of a 3x3 matrix by cofactors along the first row.
pub fn det3(m: &[[f64; 3]; 3]) -> f64 {
    m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1])
        - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
        + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0])
}
