//! Coordinates of a slice or a volume, one owner for the owners' grids (`blocks/volume_fields.py::
//! mm_grid`, `volume/fields_maps.py::field_coords`), in float32 as torch builds them: the unit
//! axis `2 centred_freqs(n)` (one FOV spans 2), the mm axis `(i - n // 2) v`, and the field axis
//! (the mm axis over the largest half-extent, or the unit axis without a voxel size).

use super::kspace::centred_freqs;

/// `2 centred_freqs(n)`: `mm_grid(.., None)`.
pub(crate) fn unit_axis(n: usize) -> Vec<f32> {
    centred_freqs(n).iter().map(|v| 2.0 * v).collect()
}

/// `(arange(n) - n // 2) v`: `mm_grid`'s axis of voxel size `v` mm.
pub(crate) fn mm_axis(n: usize, v: f64) -> Vec<f32> {
    let (dc, v) = ((n / 2) as f32, v as f32);
    (0..n).map(|i| (i as f32 - dc) * v).collect()
}

/// `field_coords`' `(y, x)` axes of an `h x w` slice.
pub(crate) fn field_axes(h: usize, w: usize, voxel: Option<[f64; 3]>) -> (Vec<f32>, Vec<f32>) {
    let ([_, y, x], _) = field_axes_3d([1, h, w], voxel);
    (y, x)
}

/// `field_coords`' `(z, y, x)` axes of a `(D, H, W)` volume and the voxels one unit of each spans:
/// the unit axes without `voxel`, else the mm axes over `max(n // 2 v)` across the axes (1 when
/// that is 0).
pub(crate) fn field_axes_3d(n: [usize; 3], voxel: Option<[f64; 3]>) -> ([Vec<f32>; 3], [f64; 3]) {
    let Some(v) = voxel else {
        return (n.map(unit_axis), n.map(|n| n as f64 / 2.0));
    };
    let half = (0..3).fold(0f64, |m, a| m.max((n[a] / 2) as f64 * v[a]));
    let half = if half == 0.0 { 1.0 } else { half };
    let over = |a: usize| {
        let mm = mm_axis(n[a], v[a]).into_iter();
        mm.map(|q| q / half as f32).collect()
    };
    (std::array::from_fn(over), v.map(|v| half / v))
}
