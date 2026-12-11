//! Python surface of the file encoders (`core/npy_writer.rs`, `core/nifti_writer.rs`): a numpy
//! array of any strides is borrowed as a `strided::View` (never copied here), the GIL is released
//! for the encode, and every file is published through `core/publish.rs` (temp sibling, fsync,
//! rename).

use super::alloc::with_dtype;
use super::core::dtype::DType;
use super::core::gzip_writer::Members;
use super::core::nifti_writer::{self, Recipe, Spec};
use super::core::npy_writer;
use super::core::npz_writer::{self, Member};
use super::core::publish::{publish, put, write_err};
use super::core::strided::{View, extent};
use super::plane::{affine_of, elem_of_descr, err};
use super::writers::{int_arg, threads_arg};
use numpy::{
    PyArrayDescrMethods, PyReadonlyArray2, PyReadonlyArrayDyn, PyUntypedArray,
    PyUntypedArrayMethods,
};
use pyo3::buffer::PyUntypedBuffer;
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyDict;
use std::io::Write;
use std::path::PathBuf;

/// A borrowed numpy array: its bytes, element type and byte order. `_lock` holds numpy's shared
/// borrow (native byte order; rust-numpy cannot borrow a big-endian array), so no Rust writer
/// mutates it while the GIL is released.
pub struct Borrowed<'a> {
    pub view: View<'a>,
    pub dtype: DType,
    pub big: bool,
    _lock: Option<Box<dyn Held + 'a>>,
}

trait Held {}
impl<T> Held for T {}

fn lock<'py>(obj: &Bound<'py, PyAny>, dtype: DType) -> PyResult<Box<dyn Held + 'py>> {
    with_dtype!(dtype, T => {
        let r = obj.extract::<PyReadonlyArrayDyn<'py, T>>()?;
        Ok(Box::new(r) as Box<dyn Held + 'py>)
    })
}

/// `(address, length)` of the memory that owns the array's bytes: the first array up the `base`
/// chain that owns its data, or the buffer a non-array base exports (an object without one, as
/// `as_strided`'s interface holder, is passed through by its own `base`). Where the chain names no
/// owner (foreign memory, a torch tensor's), the last array on it is the bound: its creator set
/// its extent, and every numpy view of it, `as_strided`'s included, hangs below it.
fn owner_range(a: &Bound<'_, PyUntypedArray>) -> PyResult<(usize, usize)> {
    let mut cur = a.clone().into_any();
    let mut last = a.clone();
    loop {
        if let Ok(arr) = cur.cast::<PyUntypedArray>() {
            // SAFETY: a live ndarray's struct is valid to read under the GIL.
            let data = unsafe { (*arr.as_array_ptr()).fields.data } as usize;
            if arr
                .getattr("flags")?
                .getattr("owndata")?
                .extract::<bool>()?
            {
                return Ok((data, arr.getattr("nbytes")?.extract()?));
            }
            last = arr.clone();
            let base = arr.getattr("base")?;
            if base.is_none() {
                break;
            }
            cur = base;
            continue;
        }
        if let Ok(b) = PyUntypedBuffer::get(&cur) {
            return Ok((b.buf_ptr() as usize, b.len_bytes()));
        }
        match cur.getattr("base") {
            Ok(base) if !base.is_none() => cur = base,
            _ => break,
        }
    }
    // SAFETY: as above.
    let data = unsafe { (*last.as_array_ptr()).fields.data } as i128;
    let item = last.dtype().itemsize();
    let reach = extent(last.shape(), last.strides(), item).map_err(err)?;
    Ok(reach.map_or((0, 0), |(lo, hi)| {
        ((data + lo).max(0) as usize, (hi - lo) as usize)
    }))
}

/// Borrow `obj` (a numpy array) without copying; the caller keeps `obj` alive. Raises when its
/// strides overflow or reach outside the memory that owns it.
pub fn borrow<'a, 'py>(name: &str, obj: &'a Bound<'py, PyAny>) -> PyResult<Borrowed<'a>> {
    let a = obj
        .cast::<PyUntypedArray>()
        .map_err(|_| PyTypeError::new_err(format!("{name} must be a numpy array")))?;
    let descr = a.dtype();
    let item = descr.itemsize();
    let dtype = elem_of_descr(&descr).ok_or_else(|| {
        PyTypeError::new_err(format!(
            "{name} has dtype {descr}; the writers take bool and numeric dtypes only"
        ))
    })?;
    let big = descr.is_native_byteorder() == Some(false);
    let (shape, strides) = (a.shape().to_vec(), a.strides().to_vec());
    // SAFETY: a live ndarray's struct is valid to read under the GIL.
    let data = unsafe { (*a.as_array_ptr()).fields.data } as usize;
    let (lo, span) = match extent(&shape, &strides, item).map_err(err)? {
        None => (0i128, 0usize),
        Some((lo, hi)) => {
            let start = data as i128 + lo;
            let outside = || {
                PyValueError::new_err(format!(
                    "{name}: shape {shape:?} strides {strides:?} reach outside the array's memory"
                ))
            };
            let span = usize::try_from(hi - lo)
                .ok()
                .filter(|&n| n <= isize::MAX as usize && start >= 0)
                .ok_or_else(outside)?;
            let (own, len) = owner_range(a)?;
            if start < own as i128 || start + span as i128 > own as i128 + len as i128 {
                return Err(outside());
            }
            (lo, span)
        }
    };
    // A big-endian array is borrowed through a native-order view of the same memory.
    let held = match big {
        true => obj.call_method1("view", (descr.call_method1("newbyteorder", ("=",))?,))?,
        false => obj.clone(),
    };
    let _lock = Some(lock(&held, dtype)?);
    // SAFETY: `[data + lo, data + lo + span)` is the checked extent of every element; it lies
    // inside the owning array's or exporter's memory, or, where numpy names no owner, inside the
    // extent the outermost array's creator set (checked above). `obj` outlives `'a` and the bytes
    // are only read, under rust-numpy's shared borrow of that memory (either byte order), which
    // refuses a concurrent mutable borrow from Rust. It cannot stop Python code in another thread
    // writing the array while the GIL is released: callers must not mutate an array they pass
    // to a writer until the call returns.
    let bytes = unsafe {
        if span == 0 {
            &[][..]
        } else {
            std::slice::from_raw_parts((data as i128 + lo) as usize as *const u8, span)
        }
    };
    let view = View::new(bytes, (-lo) as usize, shape, strides, item).map_err(err)?;
    Ok(Borrowed {
        view,
        dtype,
        big,
        _lock,
    })
}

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
    let b = borrow("array", array)?;
    py.detach(|| publish(&path, |out| npy_writer::write(out, &b.view, b.dtype, b.big)))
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
                publish(&hdr, |out| {
                    encoded(out, level, threads, |mut w| {
                        nifti_writer::pair_header(&spec).and_then(|h| put(&mut w, &h, "header"))
                    })
                })?;
                publish(&img, |out| {
                    encoded(out, level, threads, |mut w| {
                        nifti_writer::write_pair(
                            &mut std::io::sink(),
                            &mut w,
                            &b.view,
                            b.big,
                            &spec,
                        )
                    })
                })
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
        .map(|(k, v)| borrow(k, v))
        .collect::<PyResult<Vec<_>>>()?;
    let members: Vec<Member> = items
        .iter()
        .zip(&borrowed)
        .map(|((k, _), b)| Member {
            key: k,
            view: &b.view,
            dtype: b.dtype,
            big: b.big,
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
