//! `Array`: one dtype-tagged, C-contiguous buffer, owned or borrowed.
//!
//! Strides policy: C-contiguous only. An `Array` has no stride field; `strides()` is derived from
//! the shape, and the binding refuses a non-C-contiguous numpy array instead of copying it. A
//! kernel that needs another order permutes into a new buffer (`kernels::math::permute`).
//! Shapes are checked once at construction: the element count and the byte size are computed
//! with checked arithmetic, so a shape from a file or a caller cannot overflow later.

use super::super::core::dtype::DType;
use super::super::core::error::{Error, Result};
use super::super::core::half::{BF16, F16};
use super::super::core::limits::try_zeroed;
use super::super::core::reader::{Sample, as_bytes, as_bytes_mut, cast};
use super::super::core::shape::{c_strides, numel};
use num_complex::Complex;
use std::borrow::Cow;

/// The data of an `Array`, one variant per element type the plane holds.
#[derive(Clone, Debug)]
pub enum Data<'a> {
    I8(Cow<'a, [i8]>),
    U8(Cow<'a, [u8]>),
    I16(Cow<'a, [i16]>),
    U16(Cow<'a, [u16]>),
    I32(Cow<'a, [i32]>),
    U32(Cow<'a, [u32]>),
    I64(Cow<'a, [i64]>),
    U64(Cow<'a, [u64]>),
    F16(Cow<'a, [F16]>),
    BF16(Cow<'a, [BF16]>),
    F32(Cow<'a, [f32]>),
    F64(Cow<'a, [f64]>),
    C64(Cow<'a, [Complex<f32>]>),
    C128(Cow<'a, [Complex<f64>]>),
}

/// An element type of the plane. Sealed through `Sample`: every bit pattern is a valid value.
pub trait PlaneElem: Sample + Default + Send + Sync + 'static {
    const DTYPE: DType;
    fn wrap(c: Cow<'_, [Self]>) -> Data<'_>;
    fn peek<'s>(d: &'s Data<'_>) -> Option<&'s [Self]>;
    fn peek_mut<'s, 'a>(d: &'s mut Data<'a>) -> Option<&'s mut Cow<'a, [Self]>>;
}

macro_rules! elem {
    ($($t:ty => $v:ident),* $(,)?) => {$(
        impl PlaneElem for $t {
            const DTYPE: DType = DType::$v;
            fn wrap(c: Cow<'_, [Self]>) -> Data<'_> {
                Data::$v(c)
            }
            fn peek<'s>(d: &'s Data<'_>) -> Option<&'s [Self]> {
                match d {
                    Data::$v(c) => Some(c),
                    _ => None,
                }
            }
            fn peek_mut<'s, 'a>(d: &'s mut Data<'a>) -> Option<&'s mut Cow<'a, [Self]>> {
                match d {
                    Data::$v(c) => Some(c),
                    _ => None,
                }
            }
        }
    )*};
}
elem!(i8 => I8, u8 => U8, i16 => I16, u16 => U16, i32 => I32, u32 => U32, i64 => I64,
      u64 => U64, F16 => F16, BF16 => BF16, f32 => F32, f64 => F64, Complex<f32> => C64,
      Complex<f64> => C128);

/// Runs `$e` with `$c` bound to the buffer of whichever variant `$d` holds.
macro_rules! each {
    ($d:expr, $c:ident => $e:expr) => {
        match $d {
            Data::I8($c) => $e,
            Data::U8($c) => $e,
            Data::I16($c) => $e,
            Data::U16($c) => $e,
            Data::I32($c) => $e,
            Data::U32($c) => $e,
            Data::I64($c) => $e,
            Data::U64($c) => $e,
            Data::F16($c) => $e,
            Data::BF16($c) => $e,
            Data::F32($c) => $e,
            Data::F64($c) => $e,
            Data::C64($c) => $e,
            Data::C128($c) => $e,
        }
    };
}

fn dtype_of<T: PlaneElem>(_: &[T]) -> DType {
    T::DTYPE
}

/// Binds `$T` to the element type of a plane `DType`; other dtypes take the `else` arm. The
/// caller has `DType` and `F16` in scope.
macro_rules! plane_dtype {
    ($dt:expr, $T:ident => $body:expr, else $other:expr) => {{
        use num_complex::Complex as __C;
        match $dt {
            DType::U8 => {
                type $T = u8;
                $body
            }
            DType::I16 => {
                type $T = i16;
                $body
            }
            DType::U16 => {
                type $T = u16;
                $body
            }
            DType::I32 => {
                type $T = i32;
                $body
            }
            DType::F16 => {
                type $T = F16;
                $body
            }
            DType::F32 => {
                type $T = f32;
                $body
            }
            DType::F64 => {
                type $T = f64;
                $body
            }
            DType::C64 => {
                type $T = __C<f32>;
                $body
            }
            DType::C128 => {
                type $T = __C<f64>;
                $body
            }
            _ => $other,
        }
    }};
}
pub(in super::super) use plane_dtype;

#[derive(Clone, Debug)]
pub struct Array<'a> {
    shape: Vec<usize>,
    data: Data<'a>,
}

impl<'a> Array<'a> {
    /// `values` as an array of `shape`; their count must equal the shape's.
    pub fn from_cow<T: PlaneElem>(shape: &[usize], values: Cow<'a, [T]>) -> Result<Self> {
        let n = numel(shape, T::DTYPE.size())?;
        if values.len() != n {
            return Err(Error::Value(format!(
                "shape {shape:?} holds {n} elements, the buffer has {}",
                values.len()
            )));
        }
        Ok(Array {
            shape: shape.to_vec(),
            data: T::wrap(values),
        })
    }

    pub fn borrowed<T: PlaneElem>(shape: &[usize], values: &'a [T]) -> Result<Self> {
        Self::from_cow(shape, Cow::Borrowed(values))
    }

    pub fn owned<T: PlaneElem>(shape: &[usize], values: Vec<T>) -> Result<Array<'static>> {
        Array::from_cow(shape, Cow::Owned(values))
    }

    /// Zero-filled (every element type's `Default` is all-zero bits).
    pub fn zeros<T: PlaneElem>(shape: &[usize]) -> Result<Array<'static>> {
        let n = numel(shape, T::DTYPE.size())?;
        let v = try_zeroed::<T>(n, &format!("{shape:?} {:?}", T::DTYPE))?;
        Array::owned(shape, v)
    }

    /// `bytes` viewed as an array of `dt` (bool as its uint8 bytes); a misaligned or short
    /// buffer is an error.
    pub fn view_bytes(dt: DType, shape: &[usize], bytes: &'a [u8]) -> Result<Array<'a>> {
        let n = numel(shape, dt.size())?;
        macro_rules! v {
            ($T:ty) => {
                Self::borrowed::<$T>(shape, cast::<$T>(bytes, n)?)
            };
        }
        match dt {
            DType::I8 => v!(i8),
            DType::U8 | DType::Bool => v!(u8),
            DType::I16 => v!(i16),
            DType::U16 => v!(u16),
            DType::I32 => v!(i32),
            DType::U32 => v!(u32),
            DType::I64 => v!(i64),
            DType::U64 => v!(u64),
            DType::F16 => v!(F16),
            DType::BF16 => v!(BF16),
            DType::F32 => v!(f32),
            DType::F64 => v!(f64),
            DType::C64 => v!(Complex<f32>),
            DType::C128 => v!(Complex<f64>),
        }
    }

    /// Zero-filled, of any element type the plane holds.
    pub fn zeros_of(dt: DType, shape: &[usize]) -> Result<Array<'static>> {
        match dt {
            DType::I8 => Self::zeros::<i8>(shape),
            DType::U8 => Self::zeros::<u8>(shape),
            DType::I16 => Self::zeros::<i16>(shape),
            DType::U16 => Self::zeros::<u16>(shape),
            DType::I32 => Self::zeros::<i32>(shape),
            DType::U32 => Self::zeros::<u32>(shape),
            DType::I64 => Self::zeros::<i64>(shape),
            DType::U64 => Self::zeros::<u64>(shape),
            DType::F16 => Self::zeros::<F16>(shape),
            DType::BF16 => Self::zeros::<BF16>(shape),
            DType::F32 => Self::zeros::<f32>(shape),
            DType::F64 => Self::zeros::<f64>(shape),
            DType::C64 => Self::zeros::<Complex<f32>>(shape),
            DType::C128 => Self::zeros::<Complex<f64>>(shape),
            DType::Bool => Err(Error::Type("an array holds bool as its uint8 bytes".into())),
        }
    }

    pub fn dtype(&self) -> DType {
        each!(&self.data, c => dtype_of(&c[..]))
    }

    pub fn shape(&self) -> &[usize] {
        &self.shape
    }

    pub fn ndim(&self) -> usize {
        self.shape.len()
    }

    /// Checked at construction, so the product cannot overflow here.
    pub fn len(&self) -> usize {
        self.shape.iter().product()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn itemsize(&self) -> usize {
        self.dtype().size()
    }

    pub fn nbytes(&self) -> usize {
        self.len() * self.itemsize()
    }

    pub fn strides(&self) -> Vec<usize> {
        c_strides(&self.shape)
    }

    /// The elements' bytes.
    pub fn bytes(&self) -> &[u8] {
        each!(&self.data, c => as_bytes(&c[..]))
    }

    /// The bytes of an owned array, writable; a borrowed one is read-only and refuses.
    pub fn bytes_mut(&mut self) -> Result<&mut [u8]> {
        each!(&mut self.data, c => match c {
            Cow::Owned(v) => Ok(as_bytes_mut(v.as_mut_slice())),
            Cow::Borrowed(_) => Err(Error::Value("a borrowed array is read-only".into())),
        })
    }

    pub fn is_borrowed(&self) -> bool {
        each!(&self.data, c => matches!(c, Cow::Borrowed(_)))
    }

    pub fn into_data(self) -> Data<'a> {
        self.data
    }

    pub fn data(&self) -> &Data<'a> {
        &self.data
    }

    /// The elements as `T`; a TypeError when the dtype is another.
    pub fn view<T: PlaneElem>(&self) -> Result<&[T]> {
        T::peek(&self.data).ok_or_else(|| self.wrong(T::DTYPE))
    }

    /// Mutable elements of an owned array; a borrowed one is read-only and refuses.
    pub fn view_mut<T: PlaneElem>(&mut self) -> Result<&mut [T]> {
        let dt = self.dtype();
        match T::peek_mut(&mut self.data) {
            Some(Cow::Owned(v)) => Ok(v.as_mut_slice()),
            Some(Cow::Borrowed(_)) => Err(Error::Value("a borrowed array is read-only".into())),
            None => Err(Error::Type(format!(
                "array is {}, not {}",
                dt.name(),
                T::DTYPE.name()
            ))),
        }
    }

    /// The same values reshaped; the element count must not change.
    pub fn reshaped(mut self, shape: &[usize]) -> Result<Self> {
        if numel(shape, self.itemsize())? != self.len() {
            return Err(Error::Value(format!(
                "cannot reshape {:?} into {shape:?}",
                self.shape
            )));
        }
        self.shape = shape.to_vec();
        Ok(self)
    }

    /// An owned copy (a borrowed array is copied once; an owned one moves).
    pub fn into_owned(self) -> Array<'static> {
        let data = each!(self.data, c => PlaneElem::wrap(Cow::Owned(c.into_owned())));
        Array {
            shape: self.shape,
            data,
        }
    }

    fn wrong(&self, want: DType) -> Error {
        Error::Type(format!(
            "array is {}, not {}",
            self.dtype().name(),
            want.name()
        ))
    }
}

/// True when the plane holds `dt` (u8, i16, u16, i32, f16, f32, f64, complex64, complex128).
pub fn supported(dt: DType) -> bool {
    matches!(
        dt,
        DType::U8
            | DType::I16
            | DType::U16
            | DType::I32
            | DType::F16
            | DType::F32
            | DType::F64
            | DType::C64
            | DType::C128
    )
}
