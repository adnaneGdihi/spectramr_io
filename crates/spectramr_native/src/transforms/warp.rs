//! `Resample`, `Affine` and `ElasticDeformation` of `data/volumes/{resample,affine,elastic}.py` as
//! grid and transform plans for `kernels::interp` (which does all the voxel work).
//!
//! Every image goes through SimpleITK's geometry ([`itk_grid`]): `Resample` maps the input grid
//! to a spacing reference or a `(shape, affine)` grid with the identity transform and default 0;
//! `Affine` resamples on the image's own grid through the owner's scale-then-Euler chain about
//! the image centre (LPS) or the origin, its default value the owner's per-channel pad rule;
//! `ElasticDeformation` warps through the order-3 B-spline with the given control points,
//! default the channel minimum. Pad rules `mean`/`otsu` are `pad_value.rs`.

use super::super::core::error::{Error, Result};
use super::super::core::geometry::Affine;
use super::super::kernels::interp::grid::{affine_py_forward, affine_py_inverse};
use super::super::kernels::interp::{Grid, PointMap};
use super::super::sample::itk_grid::{centre_lps, grid_of, spacing_reference};

/// What `Resample` resamples onto.
pub enum Target {
    /// Output spacing in mm (`Resample(1.5)`, `Resample((1, 1, 2))`).
    Spacing([f64; 3]),
    /// An output shape and RAS affine (`Resample((shape, affine))`, a reference image).
    Grid([usize; 3], Affine),
}

/// The input and output grids of `Resample` for an image of `size` with RAS affine `a`.
pub fn resample_grids(a: &Affine, size: [usize; 3], target: &Target) -> Result<(Grid, Grid)> {
    let src = grid_of(a, size);
    let dst = match target {
        Target::Spacing(s) => spacing_reference(&src, *s)?,
        Target::Grid(shape, affine) => grid_of(affine, *shape),
    };
    Ok((src, dst))
}

/// `Affine`'s parameters as the owner holds them (degrees, RAS translation).
pub struct AffineParams {
    pub scales: [f64; 3],
    pub degrees: [f64; 3],
    pub translation: [f64; 3],
    pub image_centre: bool,
    pub invert: bool,
}

/// `Affine.get_affine_transform`'s output-to-input map for an image of `size` and affine `a`.
pub fn affine_map(p: &AffineParams, a: &Affine, size: [usize; 3]) -> Result<PointMap> {
    let finite = p.scales.iter().chain(&p.degrees).chain(&p.translation);
    if !finite.clone().all(|v| v.is_finite()) || p.scales.contains(&0.0) {
        return Err(Error::Value(format!(
            "scales {:?} must be finite and non-zero; degrees {:?} and translation {:?} finite",
            p.scales, p.degrees, p.translation
        )));
    }
    let (mut scales, mut degrees) = (p.scales, p.degrees);
    if size[2] == 1 {
        scales[2] = 1.0;
        degrees[0] = 0.0;
        degrees[1] = 0.0;
    }
    // np.radians multiplies by pi/180; ras_to_lps flips the first two components.
    let lps = [-1.0, -1.0, 1.0];
    let radians = [0, 1, 2].map(|i| lps[i] * (degrees[i] * (std::f64::consts::PI / 180.0)));
    let translation = [0, 1, 2].map(|i| lps[i] * p.translation[i]);
    let c = if p.image_centre {
        centre_lps(a, size)
    } else {
        [0.0; 3]
    };
    Ok(if p.invert {
        affine_py_forward(scales, radians, translation, c)
    } else {
        affine_py_inverse(scales, radians, translation, c)
    })
}

/// `ElasticDeformation.get_bspline_transform`'s coefficients: `cp` `(nx, ny, nz, 3)` negated
/// when inverted, the z displacement zeroed on a depth-1 volume.
pub fn elastic_coefficients(cp: &[f64], invert: bool, depth: usize) -> Result<Vec<f64>> {
    if !cp.len().is_multiple_of(3) {
        return Err(Error::Value(format!(
            "{} control-point values are not (nx, ny, nz, 3)",
            cp.len()
        )));
    }
    Ok(cp
        .iter()
        .enumerate()
        .map(|(i, &v)| {
            let v = if invert { -v } else { v };
            if depth == 1 && i % 3 == 2 { 0.0 } else { v }
        })
        .collect())
}

/// `RandomElasticDeformation.get_params`: float32 uniforms `u` as `(u - 0.5) * 2 * max` per
/// component, the first `locked` planes of axes 0 and 1 at each end zeroed (torchio locks no
/// z border).
pub fn coarse_field(u: &mut [f32], shape: [usize; 3], max: [f64; 3], locked: usize) -> Result<()> {
    let [nx, ny, nz] = shape;
    if u.len() != nx * ny * nz * 3 || 2 * locked > nx.min(ny) {
        return Err(Error::Value(format!(
            "{} draws for control grid {shape:?} with {locked} locked borders",
            u.len()
        )));
    }
    for (k, v) in u.iter_mut().enumerate() {
        let (x, y) = (k / (ny * nz * 3), (k / (nz * 3)) % ny);
        let border = |i: usize, n: usize| i < locked || i >= n - locked;
        *v = if border(x, nx) || border(y, ny) {
            0.0
        } else {
            (*v - 0.5) * 2.0 * max[k % 3] as f32
        };
    }
    Ok(())
}
