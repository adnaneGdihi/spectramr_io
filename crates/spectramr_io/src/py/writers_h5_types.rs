//! numpy arrays the numeric writer path refuses, as HDF5 element types: structured dtypes
//! (compound, with array and nested members), fixed-length `S{n}` strings, and h5py's object
//! dtypes (`h5py.vlen_dtype(x)` / `string_dtype()`, which carry `metadata={"vlen": x}`) as
//! variable-length values. An array without object members is borrowed as bytes; one with them is
//! repacked into HDF5's record layout (a 16-byte reference where numpy holds an 8-byte pointer)
//! and its values are read one Python object at a time, which the objects force.

use super::core::hdf5_ty::{Field, Ty};
use super::plane::elem_of_descr;
use super::writers_h5_payload::{Conv, payload};
use numpy::{
    PyArrayDescr, PyArrayDescrMethods, PyReadonlyArray1, PyUntypedArray, PyUntypedArrayMethods,
};
use pyo3::exceptions::PyTypeError;
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyString};

/// A variable-length member: where it is in the record tree and how its values are read.
pub(super) struct Object<'py> {
    path: Vec<String>,
    conv: Conv<'py>,
}

/// An element type and where its bytes sit in numpy's record and in the file's.
pub(super) struct Layout<'py> {
    pub ty: Ty,
    /// `(numpy offset, file offset, length)` of every byte run that is not an object.
    runs: Vec<(usize, usize, usize)>,
    pub(super) objects: Vec<Object<'py>>,
    /// Bytes the file's record is wider than numpy's so far (16-byte references for 8-byte pointers).
    shift: usize,
}

impl<'py> Layout<'py> {
    fn run(&mut self, at: usize, len: usize) {
        let to = at + self.shift;
        match self.runs.last_mut() {
            Some((a, b, n)) if *a + *n == at && *b + *n == to => *n += len,
            _ => self.runs.push((at, to, len)),
        }
    }
}

fn object_conv<'py>(py: Python<'py>, d: &Bound<'py, PyAny>) -> PyResult<(Ty, Conv<'py>)> {
    let vlen = d
        .getattr("metadata")?
        .extract::<Option<Bound<'py, PyAny>>>()?
        .map(|m| m.call_method1("get", ("vlen",)))
        .transpose()?
        .filter(|v| !v.is_none());
    let Some(v) = vlen else {
        return Err(PyTypeError::new_err(format!(
            "Object dtype {} has no native HDF5 equivalent; use spectramr_io.vlen_dtype(...) or string_dtype()",
            d.repr()?
        )));
    };
    if v.eq(py.get_type::<PyString>())? {
        return Ok((Ty::Str { utf8: true }, Conv::Str { utf8: true }));
    }
    if v.eq(py.get_type::<PyBytes>())? {
        return Ok((Ty::Str { utf8: false }, Conv::Str { utf8: false }));
    }
    let base = py.import("numpy")?.getattr("dtype")?.call1((v,))?;
    let mut scratch = Layout::new();
    match walk(py, &base, 0, &mut Vec::new(), &mut scratch)? {
        t @ Ty::Num(..) => Ok((Ty::Seq(Box::new(t)), Conv::Seq(base))),
        other => Err(PyTypeError::new_err(format!(
            "a variable-length sequence of {other:?} is not written natively; its items are numeric"
        ))),
    }
}

impl Layout<'_> {
    fn new() -> Self {
        Layout {
            ty: Ty::Fixed(1),
            runs: Vec::new(),
            objects: Vec::new(),
            shift: 0,
        }
    }
}

fn walk<'py>(
    py: Python<'py>,
    d: &Bound<'py, PyAny>,
    at: usize,
    path: &mut Vec<String>,
    l: &mut Layout<'py>,
) -> PyResult<Ty> {
    let kind: String = d.getattr("kind")?.extract()?;
    let size: usize = d.getattr("itemsize")?.extract()?;
    let names = d.getattr("names")?;
    if !names.is_none() {
        let fields = d.getattr("fields")?;
        let before = l.shift;
        let mut out = Vec::new();
        for n in names.try_iter()? {
            let name: String = n?.extract()?;
            let f = fields.get_item(&name)?;
            let offset: usize = f.get_item(1)?.extract()?;
            let file_offset = offset + l.shift - before;
            path.push(name.clone());
            let ty = walk(py, &f.get_item(0)?, at + offset, path, l)?;
            path.pop();
            out.push(Field {
                name,
                offset: file_offset,
                ty,
            });
        }
        return Ok(Ty::Compound {
            size: size + l.shift - before,
            fields: out,
        });
    }
    let sub = d.getattr("subdtype")?;
    if !sub.is_none() {
        let (base, shape): (Bound<'py, PyAny>, Vec<usize>) = sub.extract()?;
        let (objects, covered) = (l.objects.len(), l.runs.iter().map(|r| r.2).sum::<usize>());
        let ty = walk(py, &base, at, path, l)?;
        if l.objects.len() != objects || matches!(ty, Ty::Compound { .. } | Ty::Array(..)) {
            return Err(PyTypeError::new_err(
                "an array member of compounds, arrays or variable-length values is not written natively",
            ));
        }
        // The base walk covered one element; the run is the whole member.
        let now = l.runs.iter().map(|r| r.2).sum::<usize>();
        if let Some(r) = l.runs.last_mut() {
            r.2 += size - (now - covered);
        }
        return Ok(Ty::Array(Box::new(ty), shape));
    }
    match kind.as_str() {
        "S" => {
            l.run(at, size);
            Ok(Ty::Fixed(size))
        }
        "O" => {
            let (ty, conv) = object_conv(py, d)?;
            l.objects.push(Object {
                path: path.clone(),
                conv,
            });
            l.shift += 16 - size;
            Ok(ty)
        }
        "U" => Err(PyTypeError::new_err(format!(
            "No conversion path for dtype: {}",
            d.repr()?
        ))),
        "b" | "i" | "u" | "f" | "c" => {
            let descr = d.cast::<PyArrayDescr>()?;
            let dt = elem_of_descr(descr).ok_or_else(|| {
                PyTypeError::new_err(format!(
                    "{} is not an HDF5 numeric type",
                    d.repr().map_or_else(|_| "dtype".into(), |r| r.to_string())
                ))
            })?;
            l.run(at, size);
            Ok(Ty::Num(dt, descr.is_native_byteorder() == Some(false)))
        }
        _ => Err(PyTypeError::new_err(format!(
            "dtype {} is not written natively",
            d.repr()?
        ))),
    }
}

pub(super) fn layout<'py>(py: Python<'py>, dtype: &Bound<'py, PyAny>) -> PyResult<Layout<'py>> {
    let mut l = Layout::new();
    l.ty = walk(py, dtype, 0, &mut Vec::new(), &mut l)?;
    Ok(l)
}

/// Whether an array of this dtype takes the typed path: structured, `S`, or object.
pub(super) fn is_typed(dtype: &Bound<'_, PyAny>) -> PyResult<bool> {
    let kind: String = dtype.getattr("kind")?.extract()?;
    Ok(matches!(kind.as_str(), "S" | "O" | "V") || !dtype.getattr("names")?.is_none())
}

pub(super) enum Data<'py> {
    Held(PyReadonlyArray1<'py, u8>),
    Owned(Vec<u8>),
}

impl Data<'_> {
    pub fn bytes(&self) -> &[u8] {
        match self {
            Data::Held(h) => h.as_slice().unwrap_or(&[]),
            Data::Owned(v) => v,
        }
    }
}

/// An array ready for the writer: its element type, shape, the bytes of its records and the
/// variable-length values (one per slot of each element, element by element).
pub(super) struct Typed<'py> {
    pub ty: Ty,
    pub shape: Vec<usize>,
    pub data: Data<'py>,
    pub vlen: Vec<Vec<u8>>,
}

pub(super) fn typed<'py>(
    py: Python<'py>,
    name: &str,
    a: &Bound<'py, PyAny>,
) -> PyResult<Typed<'py>> {
    let arr = a
        .cast::<PyUntypedArray>()
        .map_err(|_| PyTypeError::new_err(format!("{name} must be a numpy array")))?;
    let l = layout(py, &a.getattr("dtype")?)?;
    let shape = arr.shape().to_vec();
    let np = py.import("numpy")?;
    let c = np.call_method1("ascontiguousarray", (a,))?;
    if l.objects.is_empty() {
        let raw = c
            .call_method1("reshape", (-1,))?
            .call_method1("view", ("u1",))?;
        let held = raw.extract::<PyReadonlyArray1<'py, u8>>()?;
        return Ok(Typed {
            ty: l.ty,
            shape,
            data: Data::Held(held),
            vlen: Vec::new(),
        });
    }
    let (n, size) = (shape.iter().product::<usize>(), l.ty.size());
    let np_item: usize = a.getattr("dtype")?.getattr("itemsize")?.extract()?;
    let mut records = vec![0u8; n * size];
    let carray = c.cast::<PyUntypedArray>()?;
    // SAFETY: `c` is C-contiguous, so its n * np_item bytes start at `data`; it is alive and the
    // GIL is held while they are copied out.
    let src = unsafe {
        let p = (*carray.as_array_ptr()).fields.data as *const u8;
        match n * np_item {
            0 => &[][..],
            len => std::slice::from_raw_parts(p, len),
        }
    };
    for i in 0..n {
        for &(from, to, len) in &l.runs {
            records[i * size + to..][..len].copy_from_slice(&src[i * np_item + from..][..len]);
        }
    }
    let slots = l.objects.len();
    let mut vlen = vec![Vec::new(); n * slots];
    for (s, o) in l.objects.iter().enumerate() {
        let mut col = c.clone();
        for p in &o.path {
            col = col.get_item(p)?;
        }
        let items = col.call_method0("ravel")?.call_method0("tolist")?;
        for (e, x) in items.try_iter()?.enumerate() {
            vlen[e * slots + s] = payload(&np, &o.conv, &x?)?;
        }
    }
    Ok(Typed {
        ty: l.ty,
        shape,
        data: Data::Owned(records),
        vlen,
    })
}
