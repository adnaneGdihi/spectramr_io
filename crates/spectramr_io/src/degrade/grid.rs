//! Coordinates of a one-slice volume, one owner for the owners' grids (`blocks/volume_fields.py::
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

/// The largest half-extent `max(n // 2 v)` of a `(D, H, W)` grid in mm (1 when that is 0).
pub(crate) fn half_extent(shape: [usize; 3], voxel: [f64; 3]) -> f64 {
    let half = |a: usize| (shape[a] / 2) as f64 * voxel[a];
    let most = half(0).max(half(1)).max(half(2));
    if most == 0.0 { 1.0 } else { most }
}

/// `field_coords`' `(z, y, x)` axes of a `(D, H, W)` grid: the unit axes without `voxel`, else the
/// mm axes over [`half_extent`].
pub(crate) fn volume_axes(shape: [usize; 3], voxel: Option<[f64; 3]>) -> [Vec<f32>; 3] {
    let Some(v) = voxel else {
        return shape.map(unit_axis);
    };
    let half = half_extent(shape, v) as f32;
    std::array::from_fn(|a| {
        let mm = mm_axis(shape[a], v[a]);
        mm.into_iter().map(|x| x / half).collect()
    })
}

/// [`volume_axes`]' `(y, x)` of a one-slice `h x w` grid.
pub(crate) fn field_axes(h: usize, w: usize, voxel: Option<[f64; 3]>) -> (Vec<f32>, Vec<f32>) {
    let [_, y, x] = volume_axes([1, h, w], voxel);
    (y, x)
}
