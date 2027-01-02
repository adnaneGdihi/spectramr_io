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
    let [_, ys, xs] = field_axes_3d([1, h, w], voxel);
    (ys, xs)
}

/// `field_coords`' `(z, y, x)` axes: the unit axes without `voxel`, else the mm axes over the
/// largest half-extent `max(n // 2 v)` (1 when that is 0).
pub(crate) fn field_axes_3d(dims: [usize; 3], voxel: Option<[f64; 3]>) -> [Vec<f32>; 3] {
    let Some(voxel) = voxel else {
        return dims.map(unit_axis);
    };
    let half = (0..3).fold(0f64, |m, k| m.max((dims[k] / 2) as f64 * voxel[k]));
    let half = if half == 0.0 { 1.0 } else { half } as f32;
    [0, 1, 2].map(|k| {
        let a = mm_axis(dims[k], voxel[k]);
        a.into_iter().map(|v| v / half).collect()
    })
}
