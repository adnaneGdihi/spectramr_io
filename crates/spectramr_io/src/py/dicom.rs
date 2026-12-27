//! Python surface of the DICOM reader and writer (`core/dicom*.rs`).

use super::buffer::src_of;
use super::classes::lift_entries::affine_array;
use super::core::dicom_acq::Acq;
use super::core::dicom_geometry::xyz_affine;
use super::core::dicom_label::Part;
use super::core::dicom_plan::{Float, Plan as Dicom};
use super::core::dicom_quantise::Pixels;
use super::core::dicom_series;
use super::core::dicom_volumes;
use super::core::dicom_write_tags::{Series, copied};
use super::core::dicom_writer;
use super::core::names::{List, Names};
use super::plane::{affine_of, err};
use super::read::{Record, dict, read_src_out, record, selector, to_py};
use super::writers_files::borrow;
use numpy::PyReadonlyArray2;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyTuple};
use std::path::PathBuf;

fn float_of(name: Option<&str>) -> PyResult<Option<Float>> {
    let float = name.map(Float::parse).transpose();
    float.map_err(|e| to_py("dicom", e))
}

/// `(array, attrs)` for a DICOM file, an in-memory DICOM file (`bytes`, `bytearray`,
/// `memoryview`), or a series directory ordered along the slice normal.
///
/// The stored samples, indexed by `selector` (ints, slices; Ellipsis on a file), rescaled where
/// RescaleSlope or RescaleIntercept is present (per frame for Enhanced MR; a lone tag with the
/// other at its identity). `float_dtype=None` keeps the samples raw unless some slice is
/// rescaled, then float64; `"float32"` / `"float64"` return every sample in that float,
/// computed as NumPy does in it. `attrs["affine"]` is LPS (`attrs["frame"]`); see
/// `core/dicom_geometry.rs`.
///
/// A buffer, like a file, needs the preamble, `DICM` and a file meta group. `force=True` is
/// pydicom's: it also reads a stream (or a single file) without the preamble, without `DICM`, or
/// a bare data set (explicit or implicit VR little endian); see `core/dicom_bytes.rs`. Only
/// native syntaxes decode either way, and `force` does not apply to a series directory.
///
/// `rescale=False` (a bool; anything else raises) skips the slope and intercept: the stored
/// samples, bit-masked and sign-extended per BitsStored, in the stored integer dtype (any float
/// option still converts them). `attrs["scaling_applied"]` is then False, `scl_slope` and
/// `scl_inter` are the reference slice's declared values, and `scl_slopes` / `scl_inters` give
/// each picked slice's.
///
/// The lossless compressed syntaxes RLE, JPEG lossless, JPEG-LS and JPEG 2000 decode too
/// (`core/dicom_codec.rs`). `volume` names one volume of a file or folder that holds several, as
/// [`list_dicom`] does; it is always (slice, row, col), and `attrs["volume"]` is its record.
#[pyfunction]
#[pyo3(signature = (src, selector=None, float_dtype=None, force=false, rescale=true, volume=None))]
fn read_dicom<'py>(
    py: Python<'py>,
    src: &Bound<'py, PyAny>,
    selector: Option<&Bound<'py, PyAny>>,
    float_dtype: Option<&str>,
    force: bool,
    rescale: bool,
    volume: Option<&str>,
) -> PyResult<Record<'py>> {
    let float = float_of(float_dtype)?;
    let sel = self::selector(selector, volume);
    let src = src_of(src)?;
    let plan = py.detach(|| Dicom::open_source(&src, &sel, float, force, rescale));
    record(py, plan.map_err(|e| to_py("dicom", e))?)
}

/// [`read_dicom`] (a path or a buffer, `force`) decoded straight into `out`, which must already
/// have the selection's shape and dtype; returns the attrs.
#[pyfunction]
#[pyo3(signature = (src, out, selector=None, float_dtype=None, force=false, rescale=true, volume=None))]
#[allow(clippy::too_many_arguments)]
fn read_dicom_into<'py>(
    py: Python<'py>,
    src: &Bound<'py, PyAny>,
    out: &Bound<'py, PyAny>,
    selector: Option<&Bound<'py, PyAny>>,
    float_dtype: Option<&str>,
    force: bool,
    rescale: bool,
    volume: Option<&str>,
) -> PyResult<Bound<'py, PyDict>> {
    let float = float_of(float_dtype)?;
    let sel = self::selector(selector, volume);
    let src = src_of(src)?;
    let plan = py
        .detach(|| Dicom::open_source(&src, &sel, float, force, rescale))
        .map_err(|e| to_py("dicom", e))?;
    read_src_out(py, plan, out)
}

/// The volumes a DICOM file or folder holds, one record each: its `name` (for `volume=`), `shape`,
/// series, image type and part, echo, repetition and inversion time, flip angle, b-value, direction
/// in LPS (`b_vector`) and along the array's (row, column, slice) axes (`b_vector_image`), and
/// time index; the RAS `affine` of its (x, y, z) array, `None` when the slices have no place or form
/// no even stack; the `acquisition` values it has, as `write_dicom` takes them; and `file`, the path
/// of its first slice (`None` for a buffer). Reads headers only. See `core/dicom_split.rs` for the grouping and
/// `core/dicom_names.rs` for the names.
#[pyfunction]
fn list_dicom<'py>(py: Python<'py>, src: &Bound<'py, PyAny>) -> PyResult<Vec<Bound<'py, PyDict>>> {
    let src = src_of(src)?;
    let all = py.detach(|| dicom_volumes::list(&src));
    let all = all.map_err(|e| to_py("dicom", e))?;
    let record = |(v, file): &(_, Option<PathBuf>)| {
        let d = dict(py, v)?;
        d.set_item("file", file)?;
        Ok(d)
    };
    all.iter().map(record).collect()
}

/// `{name: (array, attrs)}` of the volumes called `volumes` (all of them when `None`), each as
/// `read_dicom(src, volume=name)` returns it, over one pass of the headers. `selector` applies to
/// every volume.
#[pyfunction]
#[pyo3(signature = (src, volumes=None, selector=None, float_dtype=None, rescale=true))]
fn read_dicom_volumes<'py>(
    py: Python<'py>,
    src: &Bound<'py, PyAny>,
    volumes: Option<Vec<String>>,
    selector: Option<&Bound<'py, PyAny>>,
    float_dtype: Option<&str>,
    rescale: bool,
) -> PyResult<Bound<'py, PyDict>> {
    let float = float_of(float_dtype)?;
    let sel = self::selector(selector, None);
    let src = src_of(src)?;
    let plans = py
        .detach(|| dicom_volumes::open(&src, volumes.as_deref(), &sel, float, rescale))
        .map_err(|e| to_py("dicom", e))?;
    let out = PyDict::new(py);
    for (name, plan) in plans {
        out.set_item(name, record(py, plan)?)?;
    }
    Ok(out)
}

/// The files a read of a DICOM `folder` opens, in name order: every regular file but a `DICOMDIR`.
/// A copy of the folder (a node-local one, say) needs all of them, under the same names.
#[pyfunction]
fn dicom_files(py: Python<'_>, folder: PathBuf) -> PyResult<Vec<PathBuf>> {
    py.detach(|| dicom_series::files(&folder))
        .map_err(|e| to_py("dicom", e))
}

/// The affine of an (x, y, z) array in RAS from the one of its (row, column, slice) voxels in LPS,
/// or back (`core/dicom_geometry.rs`).
#[pyfunction]
fn dicom_xyz_affine<'py>(
    py: Python<'py>,
    affine: PyReadonlyArray2<'py, f64>,
) -> PyResult<Bound<'py, PyAny>> {
    affine_array(py, &xyz_affine(&affine_of(&affine)?))
}

/// The acquisition parameters of a written series, under the names `attrs["acquisition"]` uses.
fn acq_of(d: Option<&Bound<'_, PyDict>>) -> PyResult<Acq> {
    let mut a = Acq::default();
    for (k, v) in d.into_iter().flatten() {
        let k: String = k.extract()?;
        match k.as_str() {
            "repetition_time" => a.tr = v.extract()?,
            "echo_time" => a.te = v.extract()?,
            "inversion_time" => a.ti = v.extract()?,
            "flip_angle" => a.flip = v.extract()?,
            "magnetic_field_strength" => a.b0 = v.extract()?,
            "phase_encode_direction" => a.pe_dir = v.extract()?,
            "diffusion_b_value" => a.b_value = v.extract()?,
            "diffusion_gradient_orientation" => a.gradient = v.extract()?,
            _ => {
                return Err(PyValueError::new_err(format!(
                    "acquisition has no parameter {k:?}; the names are those of \
                     attrs[\"acquisition\"]"
                )));
            }
        }
    }
    Ok(a)
}

fn part_of(name: Option<&str>) -> PyResult<Option<Part>> {
    const PARTS: Names<Part> = Names::pairs(
        &Part::NAMES,
        "part is one of {names}; got {name:?}",
        List::Plain,
    );
    name.map(|n| PARTS.parse(n).map_err(|e| err(e.into())))
        .transpose()
}

/// Writes a (slice, row, col) array as a DICOM series: a new folder of single-frame MR images, or
/// one `.dcm` file for a single slice. `affine` maps (row, column, slice) to LPS millimetres, as
/// [`read_dicom`] returns it.
///
/// `uint8`, `uint16`, `int16` and integers that fit 16 bits are stored exactly; floats are stored
/// in 16 bits with one slope, within half a slope (`core/dicom_quantise.rs`). Complex arrays raise.
/// Every written series and image has a new UID and the image type `DERIVED\\SECONDARY\\OTHER` (or the `part`).
///
/// `source`, one DICOM file of the images the result was made from (a path or a buffer), gives the
/// patient, study and frame of reference (`core/dicom_write_tags.rs` lists the elements); without
/// it those are empty and the study is new. `acquisition` takes `attrs["acquisition"]`.
///
/// Returns `files`, `series_instance_uid`, `stored_dtype`, `scl_slope`, `max_error` (measured) and
/// `error_bound`.
#[pyfunction]
#[pyo3(signature = (path, array, affine, *, source=None, description=None, derivation=None, series_number=None, part=None, acquisition=None, slice_thickness=None))]
#[allow(clippy::too_many_arguments)]
fn write_dicom<'py>(
    py: Python<'py>,
    path: PathBuf,
    array: &Bound<'py, PyAny>,
    affine: PyReadonlyArray2<'py, f64>,
    source: Option<&Bound<'py, PyAny>>,
    description: Option<String>,
    derivation: Option<String>,
    series_number: Option<i64>,
    part: Option<&str>,
    acquisition: Option<&Bound<'py, PyDict>>,
    slice_thickness: Option<f64>,
) -> PyResult<Bound<'py, PyDict>> {
    let b = borrow("array", array)?;
    let affine = affine_of(&affine)?;
    let series = Series {
        source: source.map(src_of).transpose()?,
        description,
        derivation,
        number: series_number,
        part: part_of(part)?,
        acq: acq_of(acquisition)?,
        thickness: slice_thickness,
    };
    let px = Pixels {
        view: b.view.clone(),
        dtype: b.dtype,
        big: b.big,
    };
    let r = py
        .detach(|| dicom_writer::write(&path, &px, &affine, &series))
        .map_err(err)?;
    let out = PyDict::new(py);
    out.set_item("files", r.files)?;
    out.set_item("series_instance_uid", r.series_uid)?;
    let dtype = match (r.stored.size, r.stored.signed) {
        (1, _) => "uint8",
        (_, false) => "uint16",
        (_, true) => "int16",
    };
    out.set_item("stored_dtype", dtype)?;
    out.set_item("scl_slope", r.stored.slope.unwrap_or(1.0))?;
    out.set_item("max_error", r.max_error)?;
    out.set_item("error_bound", r.stored.slope.map_or(0.0, |s| s / 2.0))?;
    Ok(out)
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("DICOM_IDENTITY", PyTuple::new(m.py(), copied())?)?;
    m.add_function(wrap_pyfunction!(read_dicom, m)?)?;
    m.add_function(wrap_pyfunction!(read_dicom_into, m)?)?;
    m.add_function(wrap_pyfunction!(list_dicom, m)?)?;
    m.add_function(wrap_pyfunction!(read_dicom_volumes, m)?)?;
    m.add_function(wrap_pyfunction!(dicom_files, m)?)?;
    m.add_function(wrap_pyfunction!(dicom_xyz_affine, m)?)?;
    m.add_function(wrap_pyfunction!(write_dicom, m)?)
}
