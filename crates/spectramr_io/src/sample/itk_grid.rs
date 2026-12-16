//! The 4x4 RAS affine of an image as SimpleITK's LPS grid and back, in the arithmetic of
//! `data/volumes/sitk_bridge.py` (`nib_to_sitk(force_3d=True)`, `ras_affine_from_sitk`,
//! `image_center`) and `Resample.get_reference_image`.
//!
//! `grid_of` is `_metadata_from_ras_affine(affine, is_2d=False)`: spacing as [`spacing`] (numpy's
//! axis-0 sum order), direction `diag(-1, -1, 1) @ (A / spacing)`, origin `diag(-1, -1, 1) @ t`;
//! [`affine_of`] is its inverse map. Both are exact sign flips and one division or product per
//! entry, so they are bitwise against the owner. [`spacing_reference`] reproduces the reference
//! grid of a spacing target: same centre, `floor(n * s / s')` voxels, singleton axes kept.
//! Its origin is `centre - D ((n' - 1) / 2 * s')` with the 3-term sums in index order: bitwise on
//! axis-aligned grids, within an ulp of numpy's `gemv` on oblique ones.

use super::super::core::error::{Error, Result};
use super::super::core::geometry::Affine;
use super::super::kernels::interp::Grid;
use super::geometry::{apply_point, spacing};

const FLIP: [f64; 3] = [-1.0, -1.0, 1.0];

/// The LPS grid SimpleITK builds for an `(X, Y, Z)` volume with RAS affine `a`.
pub fn grid_of(a: &Affine, size: [usize; 3]) -> Grid {
    let s = spacing(a);
    let mut direction = [[0.0; 3]; 3];
    for (r, row) in direction.iter_mut().enumerate() {
        for (c, d) in row.iter_mut().enumerate() {
            *d = FLIP[r] * (a[r][c] / s[c]);
        }
    }
    Grid {
        size,
        origin: [0, 1, 2].map(|r| FLIP[r] * a[r][3]),
        spacing: s,
        direction,
    }
}

/// `ras_affine_from_sitk`: the RAS affine of an LPS grid.
pub fn affine_of(g: &Grid) -> Affine {
    let mut a = [[0.0; 4]; 4];
    for r in 0..3 {
        for c in 0..3 {
            a[r][c] = FLIP[r] * g.direction[r][c] * g.spacing[c];
        }
        a[r][3] = FLIP[r] * g.origin[r];
    }
    a[3][3] = 1.0;
    a
}

/// `image_center(shape, affine, lps=True)`: the LPS point of the volume's centre index.
pub fn centre_lps(a: &Affine, size: [usize; 3]) -> [f64; 3] {
    let p = apply_point(a, size.map(|n| (n as f64 - 1.0) / 2.0));
    [-p[0], -p[1], p[2]]
}

/// `Resample.get_reference_image(floating, spacing)`: the grid of a spacing target.
pub fn spacing_reference(g: &Grid, new_spacing: [f64; 3]) -> Result<Grid> {
    if !new_spacing.iter().all(|s| s.is_finite() && *s > 0.0) {
        return Err(Error::Value(format!(
            "Spacing must be strictly positive, not \"{new_spacing:?}\""
        )));
    }
    let maps = g.maps()?;
    let last = maps.point(g.size.map(|n| n as f64 - 1.0));
    let mut size = [0usize; 3];
    for a in 0..3 {
        let n = (g.size[a] as f64 * g.spacing[a] / new_spacing[a]).floor();
        size[a] = if g.size[a] == 1 { 1 } else { n as usize };
    }
    let half = [0, 1, 2].map(|a| (size[a] as f64 - 1.0) / 2.0 * new_spacing[a]);
    let origin = [0, 1, 2].map(|r| {
        let centre = (last[r] + g.origin[r]) / 2.0;
        let shift = (g.direction[r][0] * half[0] + g.direction[r][1] * half[1])
            + g.direction[r][2] * half[2];
        centre - shift
    });
    Ok(Grid {
        size,
        origin,
        spacing: new_spacing,
        direction: g.direction,
    })
}
