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

/// The length of each index axis's vector (numpy's axis-0 sum order).
pub fn spacing(a: &Affine) -> [f64; 3] {
    [0, 1, 2].map(|j| ((a[0][j] * a[0][j] + a[1][j] * a[1][j]) + a[2][j] * a[2][j]).sqrt())
}

pub fn affine_attr(m: &Affine) -> Attr {
    f64_array(&[4, 4], m.iter().flatten().copied())
}
