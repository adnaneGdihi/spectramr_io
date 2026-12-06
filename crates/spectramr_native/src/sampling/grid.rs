//! `GridSampler`'s patch locations (`data/volumes/grid.py`): per axis, starts strided by
//! `patch - overlap` plus one flush with the far border, every combination, sorted.

use super::super::core::error::{Error, Result};

fn triple(v: [usize; 3]) -> String {
    format!("({}, {}, {})", v[0], v[1], v[2])
}

/// `(i0, j0, k0, i1, j1, k1)` of every patch, in ascending order.
pub fn locations(
    image: [usize; 3],
    patch: [usize; 3],
    overlap: [usize; 3],
) -> Result<Vec<[usize; 6]>> {
    if (0..3).any(|a| patch[a] > image[a]) {
        return Err(Error::Value(format!(
            "Patch size {} cannot be larger than image size {}",
            triple(patch),
            triple(image)
        )));
    }
    if (0..3).any(|a| overlap[a] >= patch[a]) {
        return Err(Error::Value(format!(
            "Patch overlap {} must be smaller than patch size {}",
            triple(overlap),
            triple(patch)
        )));
    }
    if overlap.iter().any(|o| o % 2 == 1) {
        return Err(Error::Value(format!(
            "Patch overlap must be a tuple of even integers, not {}",
            triple(overlap)
        )));
    }
    let starts = [0, 1, 2].map(|a| {
        let mut s: Vec<usize> = (0..=image[a] - patch[a])
            .step_by(patch[a] - overlap[a])
            .collect();
        if s.last() != Some(&(image[a] - patch[a])) {
            s.push(image[a] - patch[a]);
        }
        s
    });
    let mut out = Vec::with_capacity(starts.iter().map(Vec::len).product());
    for &i in &starts[0] {
        for &j in &starts[1] {
            for &k in &starts[2] {
                out.push([i, j, k, i + patch[0], j + patch[1], k + patch[2]]);
            }
        }
    }
    Ok(out)
}
