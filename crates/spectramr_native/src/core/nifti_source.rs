//! NIfTI as a `Reader`: the volume or one index of its last axis, in on-disk axis order and
//! Fortran layout, native-endian; float32 when the header scales it, else the stored dtype.
//!
//! Peak memory: `.nii` unscaled = output; `.nii` scaled = output + the selection's stored bytes;
//! `.nii.gz` = compressed file + the inflated stream up to the selection's end (gzip has no
//! random access); the whole unscaled `.nii.gz` returns a view of that stream, so no output
//! copy. With the reader cache on, `.nii.gz` = output + the whole inflated stream, kept in the
//! cache and copied from on every read (a cold slice inflates the whole stream once). No threads; byte swap and scaling are `multiversion` SIMD over contiguous runs.
//!
//! Equivalence: bitwise against `readers/nifti.py` (nibabel + `decode`), data and attrs
//! (native/tests/test_nifti.py). Differences from nibabel, each pinned:
//! - big-endian files come back native-endian (`test_big_endian`);
//! - only `None`, `()` and `(Ellipsis, k)` select; anything else raises (`test_errors`);
//! - every member of a multi-member gzip is read (`test_nifti2_extension_and_multimember_gzip`).

use super::error::{Error, Result};
use super::nifti_data::{self, Opened, Select};
use super::reader::{Attr, Attrs, Layout, Order, Reader, f64_array, shape_attr};
use super::select::{Ax, Form, Selector};
use std::path::Path;

/// `None` or `()` reads the volume; `(Ellipsis, k)` reads index `k` of the last axis.
pub fn nifti_select(sel: &Selector) -> Result<Select> {
    match (sel.form, sel.items.as_slice()) {
        (Form::None, _) | (Form::Tuple, []) => Ok(Select::All),
        (Form::Tuple, [Ax::Ellipsis, Ax::Int(k)]) => Ok(Select::Last(*k)),
        _ => Err(Error::Value(format!(
            "selector must be None, () or (Ellipsis, int); got {}",
            sel.repr
        ))),
    }
}

impl Reader for Opened {
    const FORMAT: &'static str = "nifti";

    fn open(path: &Path, sel: &Selector) -> Result<Self> {
        let sel = nifti_select(sel)?;
        nifti_data::open(nifti_data::read_input(path)?, sel)
    }

    fn layout(&self) -> Layout {
        Layout {
            dtype: self.out_dtype(),
            shape: self.out_shape.clone(),
            order: Order::F,
        }
    }

    /// Keys: affine (4x4 float64, nibabel's best affine), spacing, disk_dtype, scl_slope and
    /// scl_inter (header values), scaling_applied, shape_on_disk.
    fn attrs(&self) -> Result<Attrs> {
        let h = &self.header;
        let affine = h.affine()?;
        let spacing = h.spacing().into_iter().map(Attr::Float).collect();
        Ok(vec![
            (
                "affine".into(),
                f64_array(&[4, 4], affine.into_iter().flatten()),
            ),
            ("spacing".into(), Attr::Tuple(spacing)),
            ("disk_dtype".into(), h.dtype.name().into()),
            ("scl_slope".into(), h.scl_slope.into()),
            ("scl_inter".into(), h.scl_inter.into()),
            ("scaling_applied".into(), self.scaling.is_some().into()),
            ("shape_on_disk".into(), shape_attr(&h.dims)),
        ])
    }

    fn read_into(self, out: &mut [u8]) -> Result<()> {
        self.fill(out)
    }
}
