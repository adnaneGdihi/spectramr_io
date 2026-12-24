//! HDF5 as a `Reader`: a unit-step box of one dataset, and the record of `readers/hdf5.py`
//! with attributes as h5py hands them back.
//!
//! Peak memory: output + one compressed and one decoded chunk buffer, reused across the chunks
//! the box touches (a chunk the box covers whole decodes straight into the output); contiguous
//! data is pread straight into the output. No threads.
//!
//! Equivalence: bitwise against h5py, data and record (native/tests/test_hdf5.py). Differences
//! from h5py, each pinned:
//! - a stepped slice raises instead of reading (`test_planted_selection_violations_raise`);
//! - types and filters without an exact native read raise `NotImplementedError`
//!   (`test_planted_unsupported_types_and_filters_raise`, `test_hdf5_virtual_dataset_raises`);
//! - a MATLAB `{real, imag}` compound reads as complex64/128 (h5py: a structured dtype);
//! - numpy integer scalars index like ints (h5py too; the old binding refused them)
//!   (native/tests/test_selector.py).

use super::hdf5::{self, Error, Open, Plan, Result};
use super::hdf5_data::{self, Dim};
use super::hdf5_list::fixed_bytes;
use super::reader::{Attr, Attrs, Layout, Order, Reader, no_geometry, shape_attr};
use super::select::{Selector, out_shape, resolve};
use hdf5_reader::{Attribute, Datatype, StringSize, VarLenKind};
use std::path::Path;
use std::sync::Arc;

pub struct Hdf5Source {
    open: Arc<Open>,
    plan: Arc<Plan>,
    dims: Vec<Dim>,
    shape: Vec<usize>,
}

/// The complex compound's field names: MATLAB's v7.3 `{real, imag}` when the dataset has them,
/// else h5py's `{r, i}`. A dataset that cannot be opened keeps the default; `plan` reports it.
fn complex_names(open: &Open, key: Option<&str>) -> (&'static str, &'static str) {
    let name = match key {
        Some(k) => k.trim_start_matches('/').to_string(),
        None => match hdf5::dataset_names(open.h5()).as_deref() {
            Ok([only]) => only.clone(),
            _ => return ("r", "i"),
        },
    };
    match open.h5().dataset(&name).as_ref().map(|d| d.dtype()) {
        Ok(Datatype::Compound { fields, .. }) if matches!(fields.as_slice(), [r, i] if r.name == "real" && i.name == "imag") => {
            ("real", "imag")
        }
        _ => ("r", "i"),
    }
}

fn string_value(a: &Attribute) -> Result<Attr> {
    let err = |e: hdf5_reader::error::Error| Error::Value(format!("attribute {}: {e}", a.name));
    let shape: Vec<usize> = a.shape.iter().map(|&n| n as usize).collect();
    let count: usize = shape.iter().product();
    if let Datatype::String {
        size: StringSize::Fixed(n),
        padding,
        ..
    } = &a.datatype
    {
        // Raw bytes, as h5py's `bytes_`: a fixed-length value need not be UTF-8.
        let n = (*n as usize).max(1);
        let have = a.raw_data.len() / n;
        if have < count {
            return Err(Error::Io(format!(
                "attribute {} holds {have} of {count} strings",
                a.name
            )));
        }
        let mut all = a.raw_data.chunks_exact(n).take(count);
        if shape.is_empty() {
            return Ok(Attr::Bytes(fixed_bytes(all.next().unwrap_or(&[]), padding)));
        }
        let items = all.map(<[u8]>::to_vec).collect();
        return Ok(Attr::Strs {
            shape,
            width: Some(n),
            text: false,
            padding: Some(*padding),
            items,
        });
    }
    if shape.is_empty() {
        return Ok(Attr::Str(a.read_string().map_err(err)?));
    }
    let items = a.read_strings().map_err(err)?;
    Ok(Attr::Strs {
        shape,
        width: None,
        text: true,
        padding: None,
        items: items.into_iter().map(String::into_bytes).collect(),
    })
}

/// An attribute as h5py hands it back, with scalars as plain Python values.
fn attr_value(a: &Attribute) -> Result<Attr> {
    let is_string = matches!(a.datatype, Datatype::String { .. })
        || matches!(
            a.datatype,
            Datatype::VarLen {
                kind: VarLenKind::String,
                ..
            }
        );
    if is_string {
        return string_value(a);
    }
    let dtype = hdf5::elem_of(&a.datatype)
        .map_err(|e| Error::Unsupported(format!("attribute {}: {e:?}", a.name)))?;
    let shape: Vec<usize> = a.shape.iter().map(|&n| n as usize).collect();
    let want = shape
        .iter()
        .try_fold(dtype.size(), |acc, &n| acc.checked_mul(n))
        .ok_or_else(|| Error::Io(format!("attribute {} has an impossible shape", a.name)))?;
    if a.raw_data.len() < want {
        return Err(Error::Io(format!(
            "attribute {} holds {} of {want} bytes",
            a.name,
            a.raw_data.len()
        )));
    }
    let bytes = a.raw_data[..want].to_vec();
    Ok(if a.shape.is_empty() {
        Attr::Scalar(dtype, bytes)
    } else {
        Attr::Array(dtype, shape, bytes)
    })
}

pub(super) fn attr_dict(list: &[Attribute]) -> Result<Attr> {
    let items = list.iter().map(|a| Ok((a.name.clone(), attr_value(a)?)));
    Ok(Attr::Dict(items.collect::<Result<_>>()?))
}

/// The basic index as a unit-step box: negative ints count from the end, as in h5py.
fn boxed(sel: &Selector, shape: &[u64]) -> Result<(Vec<Dim>, Vec<usize>)> {
    let shape: Vec<usize> = shape.iter().map(|&n| n as usize).collect();
    let dims = resolve(&sel.items, &shape)?;
    let mut boxes = Vec::with_capacity(dims.len());
    for (k, d) in dims.iter().enumerate() {
        if !d.is_unit() {
            return Err(Error::Value(format!(
                "axis {k}: only unit-step slices are read natively"
            )));
        }
        boxes.push(Dim {
            start: d.start as u64,
            count: d.count as u64,
        });
    }
    Ok((boxes, out_shape(&dims)))
}

impl Hdf5Source {
    /// The open file, the dataset plan and the box, for a caller that hints rather than reads.
    pub(super) fn parts(&self) -> (&std::fs::File, &Plan, &[Dim]) {
        (&self.open.file, &self.plan, &self.dims)
    }
}

impl Reader for Hdf5Source {
    const FORMAT: &'static str = "hdf5";
    const OVERWRITES: bool = true;

    /// The selection of dataset `sel.key` (the file's only dataset when `None`).
    fn open(path: &Path, sel: &Selector) -> Result<Self> {
        let p = path
            .to_str()
            .ok_or_else(|| Error::Value("path is not valid UTF-8".into()))?;
        let open = hdf5::open(p)?;
        let plan = open.plan_named(
            p,
            sel.key.as_deref(),
            complex_names(&open, sel.key.as_deref()),
        )?;
        hdf5_data::check_stored(&open.file, &plan)?;
        let (dims, shape) = boxed(sel, &plan.shape)?;
        Ok(Hdf5Source {
            open,
            plan,
            dims,
            shape,
        })
    }

    fn layout(&self) -> Layout {
        Layout {
            dtype: self.plan.elem,
            shape: self.shape.clone(),
            order: Order::C,
        }
    }

    fn attrs(&self) -> Result<Attrs> {
        let p = &self.plan;
        let mut a: Attrs = vec![
            ("source_format".into(), "hdf5".into()),
            ("key".into(), p.name.as_str().into()),
            ("shape_on_disk".into(), shape_attr(&p.shape)),
            ("disk_dtype".into(), Attr::Dtype(p.elem.name().into())),
        ];
        a.extend(no_geometry());
        a.push(("h5_attrs".into(), attr_dict(&p.attrs)?));
        a.push(("file_attrs".into(), attr_dict(&self.open.file_attrs()?)?));
        Ok(a)
    }

    /// Writes every byte of `out` or fails.
    fn read_into(self, out: &mut [u8]) -> Result<()> {
        hdf5_data::read(&self.open.file, self.open.id, &self.plan, &self.dims, out)
    }
}
