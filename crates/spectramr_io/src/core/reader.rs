//! The `Reader` contract every format implements: open a file for one selection, say what the
//! selection decodes to, describe it, and decode it into a caller buffer. The binding layer
//! drives every format through these four calls; nothing format-specific crosses it.

use super::dtype::DType;
use super::error::Result;
use super::select::{Dim, Selector};
use super::uninit;
use std::mem::MaybeUninit;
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
    pub fn nbytes(&self) -> Result<usize> {
        Ok(super::shape::numel(&self.shape, self.dtype.size())? * self.dtype.size())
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
    /// A string array with its shape: fixed-length of `width` bytes, else variable-length
    /// (`text`: UTF-8 `str`, else `bytes`); `items` are C-ordered. Needed whole for `hdf5_attrs(arrays=True)`.
    Strs {
        shape: Vec<usize>,
        width: Option<usize>,
        text: bool,
        /// The fixed-length type's padding, which the list form trims by.
        padding: Option<hdf5_reader::StringPadding>,
        items: Vec<Vec<u8>>,
    },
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
impl From<i64> for Attr {
    fn from(v: i64) -> Self {
        Attr::Int(v)
    }
}
impl From<String> for Attr {
    fn from(v: String) -> Self {
        Attr::Str(v)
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

/// A 1-D array with one value per line; `bytes` is the type's `to_ne_bytes`.
pub fn line_array<T, const N: usize>(
    dtype: DType,
    values: impl IntoIterator<Item = T>,
    bytes: fn(T) -> [u8; N],
) -> Attr {
    let b: Vec<u8> = values.into_iter().flat_map(bytes).collect();
    Attr::Array(dtype, vec![b.len() / N], b)
}

/// The indices `dim` keeps, as int64.
pub fn index_attr(dim: &Dim) -> Attr {
    line_array(
        DType::I64,
        dim.indices().map(|i| i as i64),
        i64::to_ne_bytes,
    )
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

    /// True when [`Reader::read_into_uninit`] writes every byte itself; the binding then allocates
    /// with `numpy.empty`, else with `numpy.zeros`, whose lazily zeroed pages cost no fill pass.
    const WRITES_EVERY_BYTE: bool = false;

    /// True when [`Reader::read_into`] writes every byte of `out` or fails, so a reused buffer needs
    /// no zeroing; else it may leave a byte it expects to be zero.
    const OVERWRITES: bool = false;

    /// The decoded array and the attrs, for the binding's one detached call. A reader whose attrs
    /// come from bytes it also decodes overrides this to read each byte once.
    fn read_with_attrs(self, out: &mut [u8]) -> Result<Attrs> {
        let attrs = self.attrs()?;
        self.read_into(out)?;
        Ok(attrs)
    }

    /// [`Reader::read_into`] over `numpy.empty` memory. A decoder must write each output byte
    /// exactly once and never read `out`; it may not `assume_init` the buffer to feed another
    /// decoder. The default zero-fills and decodes.
    fn read_into_uninit(self, out: &mut [MaybeUninit<u8>]) -> Result<()> {
        out.fill(MaybeUninit::new(0));
        // SAFETY: the fill above initialised every byte.
        self.read_into(unsafe { uninit::assume_init(out) })
    }

    /// [`Reader::read_with_attrs`] over `numpy.empty` memory: the attrs, then
    /// [`Reader::read_into_uninit`], so a reader that writes every byte is not zero-filled first
    /// (a 16 MiB `.cfl` paid a memset per read). A reader overriding `read_with_attrs` overrides this.
    fn read_with_attrs_uninit(self, out: &mut [MaybeUninit<u8>]) -> Result<Attrs> {
        let attrs = self.attrs()?;
        self.read_into_uninit(out)?;
        Ok(attrs)
    }
}

#[cfg(test)]
mod tests {
    use super::Reader;

    /// Only a reader that overrides `read_into_uninit` may get `numpy.empty`; the others keep
    /// `numpy.zeros`, which skips the zero-fill pass (3x slower at 96 MiB, measured 2026-12-04).
    #[test]
    fn only_npy_and_cfl_write_every_byte() {
        let got = [
            <super::super::npy::Npy as Reader>::WRITES_EVERY_BYTE,
            <super::super::cfl::Cfl as Reader>::WRITES_EVERY_BYTE,
            <super::super::hdf5_source::Hdf5Source as Reader>::WRITES_EVERY_BYTE,
            <super::super::nifti_data::Opened as Reader>::WRITES_EVERY_BYTE,
            <super::super::png_read::Png as Reader>::WRITES_EVERY_BYTE,
            <super::super::dicom_plan::Plan as Reader>::WRITES_EVERY_BYTE,
        ];
        assert_eq!(got, [true, true, false, false, false, false]);
    }
}
