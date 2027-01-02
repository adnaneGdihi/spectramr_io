//! Python surface of the file encoders (`core/npy_writer.rs`, `core/nifti_writer.rs`): a numpy
//! array of any strides is borrowed (`borrowed.rs`, never copied), the GIL is released
//! for the encode, and every file is published through `core/publish.rs` (temp sibling, fsync,
//! rename).

use super::borrowed::{borrow, borrow_npy};
use super::core::gzip_writer::Members;
use super::core::nifti_writer::{self, Recipe, Spec};
use super::core::npy_writer;
use super::core::npz_writer::{self, Member};
use super::core::publish::{publish, publish_pair, put, write_err};
use super::plane::{affine_of, err};
use super::writers::{int_arg, threads_arg};
use numpy::PyReadonlyArray2;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;
use std::io::Write;
use std::path::PathBuf;

fn gzip_of(level: Option<&Bound<'_, PyAny>>) -> PyResult<Option<i64>> {
    match level {
        Some(l) if !l.is_none() => Ok(Some(int_arg("gzip_level", Some(l), 1)?)),
        _ => Ok(None),
    }
}

/// `out`, gzipped as fixed members when `level` is set.
fn encoded(
    out: &mut impl Write,
    level: Option<i64>,
    threads: usize,
    body: impl FnOnce(&mut dyn Write) -> super::core::error::Result<()>,
) -> super::core::error::Result<()> {
    match level {
        None => body(out),
        Some(l) => {
            let mut gz = Members::new(out, l, threads).map_err(super::core::error::Error::Value)?;
            body(&mut gz)?;
            gz.finish().map(drop).map_err(write_err("gzip members"))
        }
    }
}

/// `numpy.save(path, array)`; the bytes are numpy's.
#[pyfunction]
#[pyo3(signature = (path, array))]
fn write_npy(py: Python<'_>, path: PathBuf, array: &Bound<'_, PyAny>) -> PyResult<()> {
    let b = borrow_npy("array", array)?;
    py.detach(|| publish(&path, |out| npy_writer::write(out, &b.view, &b.elem)))
        .map_err(err)
}

/// `nib.save(Nifti1Image(array, affine))` (`recipe="image"`) or `encodings.write_nifti`'s header
/// (`recipe="scanner"`, `vector` for C > 1); `.nii.gz` when `gzip_level`. `pair=True` writes
/// nibabel's `Nifti1Pair` (`.hdr` and `.img` beside each other, named by either).
#[pyfunction]
#[pyo3(signature = (path, array, affine, *, zooms=None, units=None, recipe="image", vector=false, gzip_level=None, threads=None, pair=false))]
#[allow(clippy::too_many_arguments)]
fn write_nifti(
    py: Python<'_>,
    path: PathBuf,
    array: &Bound<'_, PyAny>,
    affine: PyReadonlyArray2<'_, f64>,
    zooms: Option<Vec<f64>>,
    units: Option<String>,
    recipe: &str,
    vector: bool,
    gzip_level: Option<&Bound<'_, PyAny>>,
    threads: Option<&Bound<'_, PyAny>>,
    pair: bool,
) -> PyResult<()> {
    let b = borrow("array", array)?;
    let affine = affine_of(&affine)?;
    let recipe = match recipe {
        "image" => Recipe::Image,
        "scanner" => Recipe::Scanner { vector },
        r => {
            return Err(PyValueError::new_err(format!(
                "recipe {r:?} is not image or scanner"
            )));
        }
    };
    let level = gzip_of(gzip_level)?;
    let threads = threads_arg(threads)?;
    let shape = b.view.shape().to_vec();
    let spec = Spec {
        dtype: b.dtype,
        shape: &shape,
        affine: &affine,
        zooms: zooms.as_deref(),
        units: units.as_deref(),
        recipe,
    };
    nifti_writer::header(&spec).map_err(err)?;
    if pair {
        let (hdr, img) = pair_paths(&path)?;
        return py
            .detach(|| {
                publish_pair(
                    (&hdr, |out| {
                        encoded(out, level, threads, |mut w| {
                            nifti_writer::pair_header(&spec).and_then(|h| put(&mut w, &h, "header"))
                        })
                    }),
                    (&img, |out| {
                        encoded(out, level, threads, |mut w| {
                            let mut none = std::io::sink();
                            nifti_writer::write_pair(&mut none, &mut w, &b.view, b.big, &spec)
                        })
                    }),
                )
            })
            .map_err(err);
    }
    py.detach(|| {
        publish(&path, |out| {
            encoded(out, level, threads, |mut w| {
                nifti_writer::write(&mut w, &b.view, b.big, &spec)
            })
        })
    })
    .map_err(err)
}

/// The `.hdr` and `.img` paths of a pair named by either one (`.gz` kept), as nibabel's
/// `file_map` derives them; any other suffix raises.
fn pair_paths(path: &std::path::Path) -> PyResult<(PathBuf, PathBuf)> {
    let name = path.to_string_lossy();
    let (stem, gz) = name
        .strip_suffix(".gz")
        .map_or((&*name, ""), |s| (s, ".gz"));
    match stem.rsplit_once('.') {
        Some((root, "hdr" | "img")) => Ok((
            PathBuf::from(format!("{root}.hdr{gz}")),
            PathBuf::from(format!("{root}.img{gz}")),
        )),
        _ => Err(PyValueError::new_err(format!(
            "pair=True writes a .hdr/.img pair: path {name:?} must end in .hdr or .img (or .gz of them)"
        ))),
    }
}

/// `numpy.savez_compressed(path, **arrays)` (`compressed=False`: `numpy.savez`); members in
/// the dict's order.
#[pyfunction]
#[pyo3(signature = (path, arrays, compressed=true))]
fn write_npz(
    py: Python<'_>,
    path: PathBuf,
    arrays: &Bound<'_, PyDict>,
    compressed: bool,
) -> PyResult<()> {
    let items: Vec<(String, Bound<'_, PyAny>)> = arrays
        .iter()
        .map(|(k, v)| Ok((k.extract::<String>()?, v)))
        .collect::<PyResult<_>>()?;
    let borrowed = items
        .iter()
        .map(|(k, v)| borrow_npy(k, v))
        .collect::<PyResult<Vec<_>>>()?;
    let members: Vec<Member> = items
        .iter()
        .zip(&borrowed)
        .map(|((k, _), b)| Member {
            key: k,
            view: &b.view,
            elem: &b.elem,
        })
        .collect();
    npz_writer::check(&members).map_err(err)?;
    py.detach(|| publish(&path, |out| npz_writer::write(out, &members, compressed)))
        .map_err(err)
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(write_npz, m)?)?;
    m.add_function(wrap_pyfunction!(write_npy, m)?)?;
    m.add_function(wrap_pyfunction!(write_nifti, m)?)?;
    Ok(())
}
