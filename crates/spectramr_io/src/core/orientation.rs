//! Axis orientation of a 4x4 affine, as nibabel's `io_orientation`, `aff2axcodes`,
//! `as_closest_canonical` and `apply_affine` define it. The orientation is the nearest signed
//! axis permutation of the rotation part: the polar factor of the zoom-normalised 3x3 block
//! (nibabel's SVD `P @ Qs`), then, per input axis, the output axis of its largest component.
//!
//! Differences from nibabel, each pinned in `orientation_tests.rs`: a rank-deficient rotation
//! block raises (nibabel drops the axis and later fails or returns `None`); an exact tie between
//! two output axes (a 45-degree rotation) takes the first, where nibabel's SVD noise decides.
//! Input axes are assigned in input order, where nibabel 5.4 takes them strongest first, so a
//! strongly oblique affine can label differently; `sample::geometry::orientation` follows nibabel.

use super::error::{Error, Result};
use super::geometry::Affine;

/// For each input axis: the output axis it maps to and its sign (`true` = flipped).
pub type Ornt = [(usize, bool); 3];

pub const RAS: Ornt = [(0, false), (1, false), (2, false)];

type M3 = [[f64; 3]; 3];

const RANK_TOL: f64 = 1e-7;

fn mul(a: &M3, b: &M3) -> M3 {
    let mut o = [[0.0; 3]; 3];
    for (i, row) in o.iter_mut().enumerate() {
        for (j, v) in row.iter_mut().enumerate() {
            *v = (0..3).map(|k| a[i][k] * b[k][j]).sum();
        }
    }
    o
}

/// Eigenvalues and eigenvectors (columns) of a symmetric 3x3 by cyclic Jacobi rotations; stops
/// once the squared off-diagonal sum is below 1e-300 (`sample::geometry::jacobi_exact_zero`
/// stops only at exact zero and takes `theta.signum()`, which differs at `theta = -0.0`).
fn jacobi_tol(mut a: M3) -> ([f64; 3], M3) {
    let mut v = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    for _ in 0..64 {
        let off = a[0][1].powi(2) + a[0][2].powi(2) + a[1][2].powi(2);
        if off < 1e-300 {
            break;
        }
        for (p, q) in [(0, 1), (0, 2), (1, 2)] {
            if a[p][q] == 0.0 {
                continue;
            }
            let theta = (a[q][q] - a[p][p]) / (2.0 * a[p][q]);
            let sign = if theta < 0.0 { -1.0 } else { 1.0 };
            let t = sign / (theta.abs() + (theta * theta + 1.0).sqrt());
            let c = 1.0 / (t * t + 1.0).sqrt();
            let s = t * c;
            for row in a.iter_mut() {
                let (x, y) = (row[p], row[q]);
                row[p] = c * x - s * y;
                row[q] = s * x + c * y;
            }
            for k in 0..3 {
                let (x, y) = (a[p][k], a[q][k]);
                a[p][k] = c * x - s * y;
                a[q][k] = s * x + c * y;
            }
            for row in v.iter_mut() {
                let (x, y) = (row[p], row[q]);
                row[p] = c * x - s * y;
                row[q] = s * x + c * y;
            }
        }
    }
    ([a[0][0], a[1][1], a[2][2]], v)
}

/// The rotation block with its zoom removed, as its nearest orthogonal matrix.
fn polar(aff: &Affine) -> Result<M3> {
    let mut rs = [[0.0; 3]; 3];
    for j in 0..3 {
        let zoom = (0..3).map(|i| aff[i][j] * aff[i][j]).sum::<f64>().sqrt();
        let zoom = if zoom == 0.0 { 1.0 } else { zoom };
        for i in 0..3 {
            rs[i][j] = aff[i][j] / zoom;
        }
    }
    let mut gram = [[0.0; 3]; 3];
    for (i, row) in gram.iter_mut().enumerate() {
        for (j, g) in row.iter_mut().enumerate() {
            *g = (0..3).map(|k| rs[k][i] * rs[k][j]).sum();
        }
    }
    let (eig, v) = jacobi_tol(gram);
    let s: Vec<f64> = eig.iter().map(|e| e.max(0.0).sqrt()).collect();
    let top = s.iter().copied().fold(0.0, f64::max);
    // The Gram matrix squares the condition number, so its singular values hold ~1e-8 only.
    if top == 0.0 || s.iter().any(|&x| x <= top * RANK_TOL) {
        return Err(Error::Value(
            "affine: the rotation block is rank deficient, so it has no axis orientation".into(),
        ));
    }
    // R = RS V S^-1 V^T
    let mut inv = [[0.0; 3]; 3];
    for (i, row) in inv.iter_mut().enumerate() {
        for (j, x) in row.iter_mut().enumerate() {
            *x = (0..3).map(|k| v[i][k] * v[j][k] / s[k]).sum();
        }
    }
    Ok(mul(&rs, &inv))
}

fn check(aff: &Affine) -> Result<()> {
    match aff.iter().flatten().all(|v| v.is_finite()) {
        true => Ok(()),
        false => Err(Error::Value("affine holds a non-finite value".into())),
    }
}

/// nibabel `io_orientation(aff)` for a 4x4 affine.
pub fn io_orientation(aff: &Affine) -> Result<Ornt> {
    check(aff)?;
    let mut r = polar(aff)?;
    let mut out = RAS;
    for (j, slot) in out.iter_mut().enumerate() {
        let col = [r[0][j], r[1][j], r[2][j]];
        // `np.allclose(col, 0)`: atol 1e-8.
        if col.iter().all(|c| c.abs() <= 1e-8) {
            return Err(Error::Value(format!("affine: axis {j} has no direction")));
        }
        let mut k = 0;
        for i in 1..3 {
            if col[i].abs() > col[k].abs() {
                k = i;
            }
        }
        *slot = (k, col[k] < 0.0);
        r[k] = [0.0; 3];
    }
    Ok(out)
}

/// nibabel `aff2axcodes(aff)`: the anatomical direction each index axis increases towards.
pub fn axcodes(aff: &Affine) -> Result<[char; 3]> {
    const LABELS: [[char; 2]; 3] = [['L', 'R'], ['P', 'A'], ['I', 'S']];
    let ornt = io_orientation(aff)?;
    Ok(ornt.map(|(axis, flip)| LABELS[axis][usize::from(!flip)]))
}

/// What `as_closest_canonical` does to a volume: the axes to flip (in input order), the array
/// transpose of the three spatial axes, and the new affine. `None` when already RAS+.
pub struct Canonical {
    pub flips: [bool; 3],
    pub perm: [usize; 3],
    pub affine: Affine,
}

/// nibabel `as_closest_canonical` for a volume of spatial `shape`.
pub fn canonical(aff: &Affine, shape: [usize; 3]) -> Result<Option<Canonical>> {
    let ornt = io_orientation(aff)?;
    if ornt == RAS {
        return Ok(None);
    }
    // `apply_orientation`: flip, then transpose by `argsort(ornt[:, 0])`.
    let mut perm = [0usize; 3];
    for (j, &(out, _)) in ornt.iter().enumerate() {
        perm[out] = j;
    }
    // `inv_ornt_aff`: the permutation matrix of `ornt[:, 0]`, then the flips about the centre.
    let mut undo = [[0.0; 4]; 4];
    for (j, &(_, flip)) in ornt.iter().enumerate() {
        let sign = if flip { -1.0 } else { 1.0 };
        let centre = -(shape[j] as f64 - 1.0) / 2.0;
        undo[j][j] = sign;
        undo[j][3] = sign * centre - centre;
    }
    undo[3][3] = 1.0;
    let mut reorder = [[0.0; 4]; 4];
    for (j, &(out, _)) in ornt.iter().enumerate() {
        reorder[j][out] = 1.0;
    }
    reorder[3][3] = 1.0;
    let inv = mat4(&undo, &reorder);
    Ok(Some(Canonical {
        flips: ornt.map(|(_, f)| f),
        perm,
        affine: mat4(aff, &inv),
    }))
}

fn mat4(a: &Affine, b: &Affine) -> Affine {
    let mut o = [[0.0; 4]; 4];
    for (i, row) in o.iter_mut().enumerate() {
        for (j, v) in row.iter_mut().enumerate() {
            *v = (0..4).map(|k| a[i][k] * b[k][j]).sum();
        }
    }
    o
}

/// nibabel `apply_affine` of one point: `rzs @ p + trans`, the bottom row ignored.
pub fn apply(aff: &[f64], rows: usize, cols: usize, p: &[f64], out: &mut [f64]) {
    for (i, o) in out.iter_mut().enumerate().take(rows - 1) {
        let r = &aff[i * cols..(i + 1) * cols];
        *o = r[..cols - 1].iter().zip(p).map(|(a, x)| a * x).sum::<f64>() + r[cols - 1];
    }
}

#[cfg(test)]
#[path = "orientation_tests.rs"]
mod tests;
