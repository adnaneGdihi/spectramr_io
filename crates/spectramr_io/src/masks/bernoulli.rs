//! The 2-D Bernoulli point mask of D4 `vd_undersamp`
//! (`slice2d/sampling_vd_radial.py::degrade_variable_density_2d`): point `i` is kept when the
//! draw's uniform `i` is below its probability, then the centre block is kept whole.

use super::rules::py_slice;
use std::ops::Range;

/// The 5 x 5 block at the centre `(h // 2, w // 2)` as `(rows, cols)`, after Python's slicing.
pub fn centre_block(h: usize, w: usize) -> (Range<usize>, Range<usize>) {
    let (cy, cx) = ((h / 2) as i64, (w / 2) as i64);
    (py_slice(cy - 2, cy + 3, h), py_slice(cx - 2, cx + 3, w))
}

/// `m`, the `(h, w)` plane of uniforms, becomes the 0/1 mask: `1` where `m[i] < thr[i]`, and `1`
/// on the `rows x cols` centre block.
pub fn threshold_box(m: &mut [f32], thr: &[f32], w: usize, rows: Range<usize>, cols: Range<usize>) {
    for (v, &t) in m.iter_mut().zip(thr) {
        *v = if *v < t { 1.0 } else { 0.0 };
    }
    for y in rows {
        m[y * w + cols.start..y * w + cols.end].fill(1.0);
    }
}
