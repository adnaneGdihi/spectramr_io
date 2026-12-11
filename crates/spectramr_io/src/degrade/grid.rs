//! Coordinates of a one-slice volume, one owner for the owners' grids (`blocks/volume_fields.py::
//! mm_grid`, `volume/fields_maps.py::field_coords`), in float32 as torch builds them: the unit
//! axis `2 centred_freqs(n)` (one FOV spans 2), the mm axis `(i - n // 2) v`, and the field axis
//! (the mm axis over the largest half-extent, or the unit axis without a voxel size).

use super::kspace::centred_freqs;

/// `2 centred_freqs(n)`: `mm_grid(.., None)`.
pub(super) fn unit_axis(n: usize) -> Vec<f32> {
    centred_freqs(n).iter().map(|v| 2.0 * v).collect()
}

/// `(arange(n) - n // 2) v`: `mm_grid`'s axis of voxel size `v` mm.
pub(super) fn mm_axis(n: usize, v: f64) -> Vec<f32> {
    let (dc, v) = ((n / 2) as f32, v as f32);
    (0..n).map(|i| (i as f32 - dc) * v).collect()
}

/// `field_coords`' `(y, x)` axes of an `h x w` slice: the unit axes without `voxel`, else the mm
/// axes over `max(n // 2 v)` across `(1, h, w)` (1 when that is 0).
pub(super) fn field_axes(h: usize, w: usize, voxel: Option<[f64; 3]>) -> (Vec<f32>, Vec<f32>) {
    let Some([_, vy, vx]) = voxel else {
        return (unit_axis(h), unit_axis(w));
    };
    let half = ((h / 2) as f64 * vy).max((w / 2) as f64 * vx);
    let half = if half == 0.0 { 1.0 } else { half } as f32;
    let over = |a: Vec<f32>| a.into_iter().map(|v| v / half).collect();
    (over(mm_axis(h, vy)), over(mm_axis(w, vx)))
}
