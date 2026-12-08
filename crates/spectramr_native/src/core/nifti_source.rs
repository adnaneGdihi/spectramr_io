//! NIfTI as a `Reader`: the volume or one index of its last axis, in on-disk axis order and
//! Fortran layout, native-endian; float32 when the header scales it, else the stored dtype.
//!
//! Peak memory: `.nii` unscaled = output; `.nii` scaled = output + the selection's stored bytes;
//! `.nii.gz` = compressed file + the inflated stream up to the selection's end (gzip has no
//! random access); the whole unscaled `.nii.gz` returns a view of that stream, so no output
//! copy. With the reader cache on, and by default for a slice, `.nii.gz` = output + the whole
//! inflated stream, kept in the cache and copied from on every read (a cold slice inflates the
//! whole stream once). No threads; byte swap and scaling are `multiversion` SIMD over contiguous runs.
//!
//! Equivalence: bitwise against `readers/nifti.py` (nibabel + `decode`), data and attrs
//! (native/tests/test_nifti.py). Differences from nibabel, each pinned:
//! - big-endian files come back native-endian (`test_big_endian`);
//! - only `None`, `()` and `(Ellipsis, k)` select; anything else raises (`test_errors`);
//! - every member of a multi-member gzip is read (`test_nifti2_extension_and_multimember_gzip`).

use super::error::Result;
use super::nifti::Header;
use super::nifti_attrs::header_attrs;
use super::nifti_data::{self, Opened};
use super::npy_writer::descr;
use super::reader::{Attr, Attrs, Layout, Order, Reader, f64_array, shape_attr};
use super::select::Selector;
use super::volume_select::from_selector;
use std::path::Path;

impl Reader for Opened {
    const FORMAT: &'static str = "nifti";

    fn open(path: &Path, sel: &Selector) -> Result<Self> {
        let sel = from_selector(sel)?;
        nifti_data::open(nifti_data::read_input(path, sel)?, sel)
    }

    fn layout(&self) -> Layout {
        Layout {
            dtype: self.out_dtype(),
            shape: self.out_shape.clone(),
            order: Order::F,
        }
    }

    fn attrs(&self) -> Result<Attrs> {
        record_attrs(&self.header, self.scaling.is_some(), &self.extensions)
    }

    fn read_into(self, out: &mut [u8]) -> Result<()> {
        self.fill(out)
    }
}

/// Keys: affine (4x4 float64, nibabel's best affine), spacing (`get_zooms`), disk_dtype (with
/// the file's byte order, as `get_data_dtype`), scl_slope and scl_inter (header values),
/// scaling_applied, shape_on_disk, then `header_attrs`.
pub fn record_attrs(h: &Header, scaled: bool, extensions: &[(i64, i64)]) -> Result<Attrs> {
    let affine = h.affine()?;
    let spacing = h.spacing().into_iter().map(Attr::Float).collect();
    let mut out = vec![
        (
            "affine".into(),
            f64_array(&[4, 4], affine.into_iter().flatten()),
        ),
        ("spacing".into(), Attr::Tuple(spacing)),
        (
            "disk_dtype".into(),
            Attr::Dtype(descr(h.dtype, h.big_endian)?),
        ),
        ("scl_slope".into(), h.scl_slope.into()),
        ("scl_inter".into(), h.scl_inter.into()),
        ("scaling_applied".into(), scaled.into()),
        ("shape_on_disk".into(), shape_attr(&h.dims)),
    ];
    out.extend(header_attrs(h, extensions));
    Ok(out)
}
