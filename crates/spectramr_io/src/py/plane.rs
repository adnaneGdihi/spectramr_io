//! Shared plumbing of the data-plane bindings (`math.rs`, `arith.rs`, `sample.rs`,
//! `precision.rs`): numpy float16 as an element type, dtype detection, error mapping and the
//! aliasing check every `*_into` runs. Inputs are borrowed C-contiguous arrays, outputs are the
//! caller's arrays; the kernels run with the GIL released.

use super::super::core::dtype::DType;
use super::super::core::error::Error;
use super::super::core::geometry::Affine;
use super::super::core::half::F16;
use super::super::core::scoped_par;
use super::super::kernels::math::pad::PadMode;
use super::super::sample::array::HELD;
use super::super::transforms::stage::crop_pad::PadSpec;
use numpy::{
    Element, PyArrayDescr, PyArrayDescrMethods, PyReadonlyArray2, PyUntypedArray,
    PyUntypedArrayMethods,
};
use pyo3::exceptions::{
    PyIndexError, PyKeyError, PyNotImplementedError, PyTypeError, PyValueError,
};
use pyo3::prelude::*;
use pyo3::sync::PyOnceLock;
use pyo3::types::{PyDict, PyFloat, PyInt, PyString};

// SAFETY: `F16` is `repr(transparent)` over `u16`, the layout of numpy's float16; any bits are
// a valid value, and it holds no Python reference.
unsafe impl Element for F16 {
    const IS_COPY: bool = true;

    fn get_dtype(py: Python<'_>) -> Bound<'_, PyArrayDescr> {
        static DTYPE: PyOnceLock<Py<PyArrayDescr>> = PyOnceLock::new();
        DTYPE
            .get_or_try_init(py, || PyArrayDescr::new(py, "float16").map(Bound::unbind))
            .map(|d| d.bind(py).clone())
            // numpy always defines float16; the fallback keeps this path free of panics.
            .unwrap_or_else(|_| numpy::dtype::<u16>(py))
    }

    fn clone_ref(&self, _py: Python<'_>) -> Self {
        *self
    }
}

/// The element type of a numpy dtype from its kind and size (either byte order); `None` for
/// object, string, datetime, structured and extension dtypes. Shared with `writers_files.rs`.
pub fn elem_of_descr(d: &Bound<'_, PyArrayDescr>) -> Option<DType> {
    use DType::*;
    Some(match (d.kind(), d.itemsize()) {
        (b'b', 1) => Bool,
        (b'i', 1) => I8,
        (b'u', 1) => U8,
        (b'i', 2) => I16,
        (b'u', 2) => U16,
        (b'i', 4) => I32,
        (b'u', 4) => U32,
        (b'i', 8) => I64,
        (b'u', 8) => U64,
        (b'f', 2) => F16,
        (b'f', 4) => F32,
        (b'f', 8) => F64,
        (b'c', 8) => C64,
        (b'c', 16) => C128,
        _ => return None,
    })
}

/// The plane dtype of a native-endian numpy array; anything else is a TypeError naming it.
pub fn dtype_of(_py: Python<'_>, name: &str, a: &Bound<'_, PyAny>) -> PyResult<DType> {
    let arr = a
        .cast::<PyUntypedArray>()
        .map_err(|_| PyTypeError::new_err(format!("{name} must be a numpy array")))?;
    let dt = arr.dtype();
    let native = dt.is_native_byteorder() != Some(false);
    elem_of_descr(&dt)
        .filter(|k| native && HELD.contains(k))
        .ok_or_else(|| {
            let held: Vec<&str> = HELD
                .iter()
                .filter(|d| **d != DType::BF16)
                .map(|d| d.name())
                .collect();
            PyTypeError::new_err(format!(
                "{name} has dtype {dt}; the plane holds {}",
                held.join(", ")
            ))
        })
}

pub fn shape_of(a: &Bound<'_, PyAny>) -> PyResult<Vec<usize>> {
    Ok(a.cast::<PyUntypedArray>()?.shape().to_vec())
}

/// The dtype of a numpy array as its `str` (`"float32"`, `"int16"`, ...), for the kernels that
/// accept dtypes the plane does not hold (`dispatch!`).
pub fn dtype_name(name: &str, a: &Bound<'_, PyAny>) -> PyResult<String> {
    let arr = a
        .cast::<PyUntypedArray>()
        .map_err(|_| PyTypeError::new_err(format!("{name} must be a numpy array")))?;
    arr.dtype().getattr("name")?.extract::<String>()
}

/// The thread count of one call: `threads`, else the library's (`set_num_threads`, `RAYON_NUM_THREADS`).
pub fn threads_of(threads: Option<usize>) -> PyResult<usize> {
    match threads {
        Some(0) => Err(PyValueError::new_err("threads must be positive")),
        Some(n) => Ok(n),
        None => scoped_par::threads().map_err(|e| PyValueError::new_err(e.0)),
    }
}

/// A CropOrPad plan's per-axis `(ini, fin)` pairs as the owner's flat 6-tuple.
pub type Six = (usize, usize, usize, usize, usize, usize);

pub fn six(v: Option<[(usize, usize); 3]>) -> Option<Six> {
    v.map(|p| (p[0].0, p[0].1, p[1].0, p[1].1, p[2].0, p[2].1))
}

pub fn pairs(v: Option<Six>) -> Option<[(usize, usize); 3]> {
    v.map(|s| [(s.0, s.1), (s.2, s.3), (s.4, s.5)])
}

/// A Python padding mode as given: a name, a number (a constant fill), a callable.
pub fn pad_spec(mode: &Bound<'_, PyAny>) -> PyResult<PadSpec> {
    if mode.is_instance_of::<PyString>() {
        return Ok(PadSpec::Named(mode.extract()?));
    }
    if mode.is_instance_of::<PyFloat>() || mode.is_instance_of::<PyInt>() {
        return Ok(PadSpec::Number(mode.extract()?));
    }
    if mode.is_callable() {
        return Ok(PadSpec::Callable);
    }
    // Other numbers (numpy scalars) are constant fills, as `numbers.Number` admits them.
    if let Ok(v) = mode.extract::<f64>() {
        return Ok(PadSpec::Number(v));
    }
    Err(PyTypeError::new_err(format!(
        "padding mode must be a name or a number, got {}",
        mode.repr()?
    )))
}

/// A Python padding mode and its fill; a named mode other than `"constant"` keeps `value`.
pub fn mode_of(mode: &Bound<'_, PyAny>, value: f64) -> PyResult<(PadMode, f64)> {
    let spec = pad_spec(mode)?;
    let (m, v) = spec.resolve().map_err(err)?;
    let named = matches!(spec, PadSpec::Named(_)) && m != PadMode::Constant;
    Ok((m, if named { value } else { v }))
}

/// Refuses an affine whose shape is not `(4, 4)`.
pub fn check_affine_shape(shape: &[usize]) -> PyResult<()> {
    if shape != [4, 4] {
        return Err(PyValueError::new_err(format!(
            "Affine shape must be (4, 4), not {shape:?}"
        )));
    }
    Ok(())
}

/// A `(4, 4)` float64 numpy affine as the plane's `Affine`.
pub fn affine_of(a: &PyReadonlyArray2<'_, f64>) -> PyResult<Affine> {
    let v = a.as_array();
    check_affine_shape(v.shape())?;
    let mut out = [[0.0; 4]; 4];
    for (i, row) in out.iter_mut().enumerate() {
        for (j, x) in row.iter_mut().enumerate() {
            *x = v[[i, j]];
        }
    }
    Ok(out)
}

/// Refuses an output that may share memory with an input (`numpy.may_share_memory`).
pub fn no_overlap(py: Python<'_>, x: &Bound<'_, PyAny>, out: &Bound<'_, PyAny>) -> PyResult<()> {
    let shares = py
        .import("numpy")?
        .getattr("may_share_memory")?
        .call1((x, out))?;
    if shares.is_truthy()? {
        return Err(PyValueError::new_err("out must not overlap an input"));
    }
    Ok(())
}

/// `out` must have the dtype of `x`.
pub fn same_dtype(py: Python<'_>, x: &Bound<'_, PyAny>, out: &Bound<'_, PyAny>) -> PyResult<DType> {
    let dt = dtype_of(py, "x", x)?;
    let od = dtype_of(py, "out", out)?;
    if od != dt {
        return Err(PyTypeError::new_err(format!(
            "out is {}, x is {}",
            od.name(),
            dt.name()
        )));
    }
    Ok(dt)
}

/// A core error or refusal as its Python exception: the one mapper of the binding.
pub fn err(e: Error) -> PyErr {
    match e {
        Error::Io(m) => pyo3::exceptions::PyOSError::new_err(m),
        Error::Value(m) => PyValueError::new_err(m),
        Error::Index(m) => PyIndexError::new_err(m),
        Error::Key(m) => PyKeyError::new_err(m),
        Error::Type(m) => PyTypeError::new_err(m),
        Error::Unsupported(m) => PyNotImplementedError::new_err(m),
        Error::Runtime(m) => pyo3::exceptions::PyRuntimeError::new_err(m),
        Error::Overflow(m) => pyo3::exceptions::PyOverflowError::new_err(m),
        Error::Skip(m) => pyo3::exceptions::PyRuntimeError::new_err(m),
        Error::MklUnavailable(m) => super::runtime::NativeMklUnavailable::new_err(m),
        Error::Memory(m) => pyo3::exceptions::PyMemoryError::new_err(m),
    }
}

/// Run `$body` with `$T` bound to the element type of `$dt` (a plane dtype numpy names).
macro_rules! by_dtype {
    ($dt:expr, $T:ident => $body:expr) => {{
        super::super::sample::array::plane_dtype!($dt, $T => $body,
            else Err(pyo3::exceptions::PyTypeError::new_err(format!("{:?} is not a plane dtype", $dt))))
    }};
}
pub(super) use by_dtype;

/// Borrow `x` read-only and `out` writable as typed C-contiguous slices, then run `$body`
/// with them bound to `$s` and `$d`.
macro_rules! with_io {
    ($T:ty, $x:expr, $out:expr, |$s:ident, $d:ident, $xs:ident| $body:expr) => {{
        let xr: numpy::PyReadonlyArrayDyn<'_, $T> = $x.extract()?;
        let mut ow: numpy::PyReadwriteArrayDyn<'_, $T> = $out.extract()?;
        let $xs: Vec<usize> = {
            use numpy::PyUntypedArrayMethods as _;
            xr.shape().to_vec()
        };
        let $s = super::c_slice("x", &xr)?;
        let $d = super::c_slice_mut("out", &mut ow)?;
        $body
    }};
}
pub(super) use with_io;

/// Run `$body` with `$t` bound to the Rust type of numpy dtype string `$d`, over the listed types.
macro_rules! dispatch {
    ($d:expr, $what:expr, |$t:ident| $body:expr, [$($ty:ty => $n:literal),* $(,)?]) => {{
        match $d.as_str() {
            $($n => { type $t = $ty; $body })*
            other => Err(pyo3::exceptions::PyTypeError::new_err(format!(
                "{} does not accept dtype {other}", $what
            ))),
        }
    }};
}
pub(super) use dispatch;

/// A parameter dict read key by key; [`Params::done`] refuses any key nothing read.
pub struct Params<'a, 'py> {
    d: Option<&'a Bound<'py, PyDict>>,
    used: Vec<&'static str>,
}

impl<'a, 'py> Params<'a, 'py> {
    pub fn new(d: Option<&'a Bound<'py, PyDict>>) -> Self {
        Self {
            d,
            used: Vec::new(),
        }
    }

    pub fn opt<T: for<'b> FromPyObject<'b, 'py>>(
        &mut self,
        k: &'static str,
    ) -> PyResult<Option<T>> {
        self.used.push(k);
        match self.d.map(|d| d.get_item(k)).transpose()?.flatten() {
            Some(v) if !v.is_none() => v.extract().map(Some).map_err(Into::into),
            _ => Ok(None),
        }
    }

    pub fn req<T: for<'b> FromPyObject<'b, 'py>>(&mut self, k: &'static str) -> PyResult<T> {
        self.opt(k)?
            .ok_or_else(|| PyKeyError::new_err(format!("missing parameter {k:?}")))
    }

    #[cfg(feature = "parity")]
    pub fn f(&mut self, k: &'static str) -> PyResult<f64> {
        self.req(k)
    }

    /// `line_axis`: `"y"` (lines along dim -2) is `Some(true)`, `"x"` `Some(false)`.
    #[cfg(feature = "parity")]
    pub fn axis(&mut self, k: &'static str, required: bool) -> PyResult<Option<bool>> {
        match self.opt::<String>(k)?.as_deref() {
            Some("y") => Ok(Some(true)),
            Some("x") => Ok(Some(false)),
            None if !required => Ok(None),
            other => Err(PyValueError::new_err(format!(
                "{k} must be 'y' or 'x', got {other:?}"
            ))),
        }
    }

    pub fn done(self) -> PyResult<()> {
        self.done_listing("")
    }

    /// [`done`](Self::done) whose refusal ends with `listing`, the legal keys.
    pub fn done_listing(self, listing: &str) -> PyResult<()> {
        self.d.map_or(Ok(()), |d| {
            refuse_unknown(d, &self.used, |k| {
                PyValueError::new_err(format!("unknown parameter {k:?}{listing}"))
            })
        })
    }
}

/// Refuses the first key of `d` outside `known`, with the caller's exception and text.
pub fn refuse_unknown(
    d: &Bound<'_, PyDict>,
    known: &[&str],
    refuse: impl Fn(&str) -> PyErr,
) -> PyResult<()> {
    for k in d.keys() {
        let k: String = k.extract()?;
        if !known.contains(&k.as_str()) {
            return Err(refuse(&k));
        }
    }
    Ok(())
}
