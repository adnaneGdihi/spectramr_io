//! MATLAB v7.3 `.mat` variables: an HDF5 dataset read by the native HDF5 reader, with MATLAB's
//! complex compound (`real`, `imag`) and its `MATLAB_class` attribute.
//!
//! Axis convention: MATLAB stores column-major, and HDF5 is row-major with the dims reversed. A
//! MATLAB array of dims `(m, n)` is an HDF5 dataset of shape `(n, m)`, and its bytes are the
//! Fortran layout of `(m, n)`. So the result has MATLAB's dims with `Order::F`, and the box is
//! read with the selection's axes reversed: no transpose, no copy. The result's logical index is
//! therefore MATLAB's, which equals scipy's for the same file; h5py's `[()]` gives the reversed
//! shape and `.T` of this array.
//!
//! Peak memory: output only; the HDF5 reader's chunk buffers as for any `read_hdf5`.
//!
//! Refused: a `MATLAB_class` other than numeric or logical (char, cell, struct, sparse,
//! function handle, object), named in the error. A logical is uint8 0/1, as h5py returns it. A
//! dataset with no `MATLAB_class` is returned as stored.

use super::dtype::DType;
use super::error::{Error, Result};
use super::hdf5::{self, Open, Plan};
use super::hdf5_data::{self, Dim as HDim};
use super::reader::{Attr, Attrs, Layout, Order, shape_attr};
use super::select::{Dim, Selector, out_shape, resolve};
use std::sync::Arc;

const NUMERIC_CLASSES: [&str; 10] = [
    "double", "single", "int8", "uint8", "int16", "uint16", "int32", "uint32", "int64", "uint64",
];

pub struct V73 {
    open: Arc<Open>,
    plan: Arc<Plan>,
    class: Option<String>,
    key: String,
    matlab: Vec<usize>,
    dtype: DType,
    dims: Vec<Dim>,
    /// The selection on the reversed axes, as the HDF5 box.
    hbox: Vec<HDim>,
}

impl V73 {
    pub fn open(path: &str, sel: &Selector) -> Result<V73> {
        let key = sel
            .key
            .as_deref()
            .filter(|k| !k.is_empty())
            .ok_or_else(|| Error::Value("name a MAT variable: key='var' or 'var/field'".into()))?;
        let open = hdf5::open(path)?;
        let plan = open.plan_named(path, Some(key), ("real", "imag"))?;
        let class = match plan.attrs.iter().find(|a| a.name == "MATLAB_class") {
            Some(a) => Some(
                a.read_string()
                    .map_err(|e| Error::Value(format!("MATLAB_class of {key:?}: {e}")))?,
            ),
            None => None,
        };
        // An empty variable is stored as a uint64 vector of its dims, flagged `MATLAB_empty`;
        // read as data it would be the dims themselves.
        if plan.attrs.iter().any(|a| a.name == "MATLAB_empty") {
            return Err(Error::Unsupported(format!(
                "MAT v7.3 empty variable {key:?} (MATLAB_empty)"
            )));
        }
        let dtype = match class.as_deref() {
            None => plan.elem,
            Some("logical") if matches!(plan.elem, DType::U8 | DType::Bool) => plan.elem,
            Some(c) if NUMERIC_CLASSES.contains(&c) => plan.elem,
            Some(c) => {
                return Err(Error::Unsupported(format!("MAT v7.3 {c} variable {key:?}")));
            }
        };
        let matlab: Vec<usize> = plan.shape.iter().rev().map(|&n| n as usize).collect();
        let dims = resolve(&sel.items, &matlab)?;
        if let Some((k, _)) = dims.iter().enumerate().find(|(_, d)| !d.is_unit()) {
            return Err(Error::Value(format!(
                "axis {k}: only unit-step slices are read natively"
            )));
        }
        let hbox = dims
            .iter()
            .rev()
            .map(|d| HDim {
                start: d.start as u64,
                count: d.count as u64,
            })
            .collect();
        Ok(V73 {
            open,
            plan,
            class,
            key: key.to_string(),
            matlab,
            dtype,
            dims,
            hbox,
        })
    }

    pub fn layout(&self) -> Layout {
        Layout {
            dtype: self.dtype,
            shape: out_shape(&self.dims),
            order: Order::F,
        }
    }

    pub fn attrs(&self) -> Attrs {
        vec![
            ("source_format".into(), "mat_v73".into()),
            ("key".into(), Attr::Str(self.key.clone())),
            ("matlab_dims".into(), shape_attr(&self.matlab)),
            (
                "matlab_class".into(),
                self.class
                    .as_ref()
                    .map_or(Attr::None, |c| Attr::Str(c.clone())),
            ),
            (
                "disk_dtype".into(),
                Attr::Dtype(self.plan.elem.name().into()),
            ),
        ]
    }

    pub fn read_into(self, out: &mut [u8]) -> Result<()> {
        hdf5_data::read(&self.open.file, self.open.id, &self.plan, &self.hbox, out)
    }
}
