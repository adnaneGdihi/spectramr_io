//! NIfTI as a `Reader`: the volume or one index of its last axis, in on-disk axis order and
//! Fortran layout, native-endian; float32 when the header scales it, else the stored dtype.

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
