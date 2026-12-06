//! In-plane voxel spacing from a file's ISMRMRD header, after `nifti_export.parse_ismrmrd_geometry`
//! as `_header_voxel_spacing` (`torchio_subject_builder.py`) calls it: `(row_mm, col_mm)` of an
//! array with `n_slices` slices of `rows x cols`, or `None` where the owner's parse raises
//! `GeometryUnavailableError` (the item is then left unstamped, as the owner leaves it).
//!
//! The header is read by `core::ismrmrd_xml::header_attrs` (encoding 0, the owner's first
//! `encoding/reconSpace`). Equivalence: the same value or `None` for every header the owner
//! parses; a header that scanner rejects (another root element, a non-numeric TR) gives `None`
//! where the owner may still find a spacing. Peak memory: the header's leaves.

use super::super::core::ismrmrd_xml::header_attrs;
use super::super::core::reader::Attr;

const INPLANE_MM: (f64, f64) = (0.05, 10.0);
const SLICE_MM: (f64, f64) = (0.1, 20.0);

fn triplet(attrs: &[(String, Attr)], key: &str) -> Option<[f64; 3]> {
    let Attr::Tuple(v) = &attrs.iter().find(|(k, _)| k == key)?.1 else {
        return None;
    };
    let mut out = [0.0; 3];
    for (o, a) in out.iter_mut().zip(v) {
        *o = match a {
            Attr::Int(i) => *i as f64,
            Attr::Float(x) => *x,
            _ => return None,
        };
    }
    (v.len() == 3).then_some(out)
}

fn plausible(v: f64, (lo, hi): (f64, f64)) -> bool {
    v.is_finite() && lo <= v && v <= hi
}

/// `(row_mm, col_mm)`, or `None` when the header pins no spacing for this array.
pub fn inplane_spacing(xml: &str, n_slices: usize, rows: usize, cols: usize) -> Option<[f64; 2]> {
    let attrs = header_attrs(xml, 0).ok()?;
    let [mx, my, mz] = triplet(&attrs, "recon_matrix")?;
    let [fx, fy, fz] = triplet(&attrs, "recon_fov_mm")?;
    let (rows_f, cols_f) = (rows as f64, cols as f64);
    let direct = mx >= cols_f && my >= rows_f;
    let transposed = mx >= rows_f && my >= cols_f;
    if direct && transposed && rows != cols && (mx, my) != (cols_f, rows_f) {
        return None;
    }
    let (row_mm, col_mm, recon_rows, recon_cols) = if direct {
        (fy / my, fx / mx, my, mx)
    } else if transposed {
        (fx / mx, fy / my, mx, my)
    } else {
        return None;
    };
    let odd = |a: f64, b: f64| (a - b).rem_euclid(2.0) != 0.0;
    if (recon_rows, recon_cols) != (rows_f, cols_f)
        && (odd(recon_rows, rows_f) || odd(recon_cols, cols_f))
    {
        return None;
    }
    let slice_mm = if mz == n_slices as f64 && fz > 0.0 {
        fz / mz
    } else if mz == 1.0 && fz > 0.0 {
        fz
    } else {
        return None;
    };
    (plausible(slice_mm, SLICE_MM)
        && plausible(row_mm, INPLANE_MM)
        && plausible(col_mm, INPLANE_MM))
    .then_some([row_mm, col_mm])
}
