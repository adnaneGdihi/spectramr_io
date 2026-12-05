//! The `Reader` contract every format implements: open a file for one selection, say what the
//! selection decodes to, describe it, and decode it into a caller buffer. The binding layer
//! drives every format through these four calls; nothing format-specific crosses it.

use super::dtype::DType;
use super::error::{Error, Result};
use super::select::Selector;
use std::path::Path;

/// Memory order of the returned array: C, or Fortran for formats stored column-major (NIfTI).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Order {
    C,
    F,
}

/// What a selection decodes to.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Layout {
    pub dtype: DType,
    pub shape: Vec<usize>,
    pub order: Order,
}

impl Layout {
    pub fn nbytes(&self) -> usize {
        self.shape.iter().product::<usize>() * self.dtype.size()
    }
}

/// A metadata value, built without Python and converted to its Python twin by the binding.
#[derive(Clone, Debug, PartialEq)]
pub enum Attr {
    None,
    Bool(bool),
    Int(i64),
    Float(f64),
    Str(String),
    Bytes(Vec<u8>),
    /// `numpy.dtype(spelling)`, byte order included (`">u2"`).
    Dtype(String),
    Tuple(Vec<Attr>),
    List(Vec<Attr>),
    /// A C-ordered numpy array of native-endian `bytes`.
    Array(DType, Vec<usize>, Vec<u8>),
    /// A 0-d array's `.item()`: the Python scalar.
    Scalar(DType, Vec<u8>),
    Dict(Attrs),
}

pub type Attrs = Vec<(String, Attr)>;

impl From<bool> for Attr {
    fn from(v: bool) -> Self {
        Attr::Bool(v)
    }
}
impl From<f64> for Attr {
    fn from(v: f64) -> Self {
        Attr::Float(v)
    }
}
impl From<&str> for Attr {
    fn from(v: &str) -> Self {
        Attr::Str(v.to_owned())
    }
}
impl<T: Into<Attr>> From<Option<T>> for Attr {
    fn from(v: Option<T>) -> Self {
        v.map_or(Attr::None, Into::into)
    }
}

/// The geometry and scaling keys of a format that has neither: no affine, no spacing, identity
/// scaling, nothing applied.
pub fn no_geometry() -> [(String, Attr); 5] {
    [
        ("affine".into(), Attr::None),
        ("spacing".into(), Attr::None),
        ("scl_slope".into(), 1.0.into()),
        ("scl_inter".into(), 0.0.into()),
        ("scaling_applied".into(), false.into()),
    ]
}

/// A shape as a tuple of ints.
pub fn shape_attr<T: Copy + TryInto<i64>>(dims: &[T]) -> Attr {
    Attr::Tuple(
        dims.iter()
            .map(|&d| Attr::Int(d.try_into().unwrap_or(i64::MAX)))
            .collect(),
    )
}

/// A float64 array of `shape` from row-major values.
pub fn f64_array(shape: &[usize], values: impl IntoIterator<Item = f64>) -> Attr {
    let bytes = values.into_iter().flat_map(f64::to_ne_bytes).collect();
    Attr::Array(DType::F64, shape.to_vec(), bytes)
}

pub trait Reader: Sized + Send {
    /// The name in `NotImplementedError("native {FORMAT} reader: ...")`.
    const FORMAT: &'static str;

    /// Parse what the selection needs (header, member, geometry); decode no samples yet.
    fn open(path: &Path, sel: &Selector) -> Result<Self>;

    fn layout(&self) -> Layout;

    fn attrs(&self) -> Result<Attrs>;

    /// Decode the selection into `out`, exactly `layout().nbytes()` bytes in `layout().order`.
    fn read_into(self, out: &mut [u8]) -> Result<()>;

    /// The decoded array and the attrs, for the binding's one detached call. A reader whose attrs
    /// come from bytes it also decodes overrides this to read each byte once.
    fn read_with_attrs(self, out: &mut [u8]) -> Result<Attrs> {
        let attrs = self.attrs()?;
        self.read_into(out)?;
        Ok(attrs)
    }
}

/// `out` as `n` values of `T`. The binding allocates typed arrays, so a misaligned buffer is a bug.
pub fn cast_mut<T: Copy>(out: &mut [u8], n: usize) -> Result<&mut [T]> {
    // SAFETY: the readers' sample types (ints, floats) have no invalid bit patterns, and the
    // prefix and length are checked before the slice is used.
    let (pre, mid, _) = unsafe { out.align_to_mut::<T>() };
    if !pre.is_empty() || mid.len() < n {
        return Err(Error::Value(format!(
            "output buffer is not an aligned {} buffer of {n} elements",
            std::any::type_name::<T>()
        )));
    }
    Ok(&mut mid[..n])
}
