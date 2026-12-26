//! The affine of a Philips PAR/REC volume in the LPS patient frame, from the mid-slice angulation and off-centre
//! of the general information and the slice orientation, spacing, thickness and gap of the images.
//!
//! The header's axes are AP, FH, RL, which are the P, S and L axes of LPS in another order. The
//! rotation is `R_RL R_AP R_FH`, and the slice orientation gives the axes a stored image has before
//! it. Both conventions are nibabel's (`parrec.py`, MIT), found there by comparison with converted scans.

use super::geometry::{Affine, affine};
use super::parrec_header::Par;

type M3 = [[f64; 3]; 3];

fn mul(a: &M3, b: &M3) -> M3 {
    std::array::from_fn(|i| std::array::from_fn(|j| (0..3).map(|k| a[i][k] * b[k][j]).sum()))
}

/// Rotation by `deg` about axis `k`.
fn rotation(k: usize, deg: f64) -> M3 {
    let (s, c) = deg.to_radians().sin_cos();
    let (i, j) = ((k + 1) % 3, (k + 2) % 3);
    let mut m = [[0.0; 3]; 3];
    m[k][k] = 1.0;
    m[i][i] = c;
    m[j][j] = c;
    m[i][j] = -s;
    m[j][i] = s;
    m
}

/// Image axes (columns x, y, slice) in (P, S, L) for an orientation code.
fn axes(orientation: i64) -> Option<M3> {
    match orientation {
        1 => Some([[0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0]]),
        2 => Some([[1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, -1.0]]),
        3 => Some([[0.0, 0.0, 1.0], [0.0, -1.0, 0.0], [1.0, 0.0, 0.0]]),
        _ => None,
    }
}

/// `(affine, spacing)`, or `None` when the images do not share one orientation and spacing or the
/// header lacks the angles.
pub fn volume(par: &Par, shape: [usize; 3]) -> Option<(Affine, [f64; 3])> {
    let first = &par.images[0];
    let same = par.images.iter().all(|i| {
        i.orientation == first.orientation
            && i.spacing == first.spacing
            && i.thickness_gap == first.thickness_gap
    });
    let angles = par.three("Angulation midslice")?;
    let center = par.three("Off Centre midslice")?;
    let base = axes(first.orientation).filter(|_| same)?;
    let rot = mul(
        &mul(&rotation(2, angles[2]), &rotation(0, angles[0])),
        &rotation(1, angles[1]),
    );
    let m = mul(&rot, &base);
    let spacing = [
        first.spacing[0],
        first.spacing[1],
        first.thickness_gap[0] + first.thickness_gap[1],
    ];
    // Rows (P, S, L) to (L, P, S).
    let row = [2, 0, 1];
    let cols: M3 = std::array::from_fn(|k| std::array::from_fn(|i| m[row[i]][k] * spacing[k]));
    let origin = std::array::from_fn(|i| {
        let half = |k: usize| cols[k][i] * (shape[k] as f64 - 1.0) / 2.0;
        center[row[i]] - half(0) - half(1) - half(2)
    });
    Some((affine(cols, origin), spacing))
}
