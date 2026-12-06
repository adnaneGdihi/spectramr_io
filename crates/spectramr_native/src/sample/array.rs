//! `Array`: one dtype-tagged, C-contiguous buffer, owned or borrowed.
//!
//! Strides policy: C-contiguous only. An `Array` has no stride field; `strides()` is derived from
//! the shape, and the binding refuses a non-C-contiguous numpy array instead of copying it. A
//! kernel that needs another order permutes into a new buffer (`kernels::math::permute`).
//! Shapes are checked once at construction: the element count and the byte size are computed
//! with checked arithmetic, so a shape from a file or a caller cannot overflow later.

use super::super::core::dtype::DType;
use super::super::core::error::{Error, Result};
use super::super::core::half::F16;
use super::super::core::limits::try_zeroed;
use super::super::core::reader::Sample;
use super::super::core::shape::{c_strides, numel};
use num_complex::Complex;
use std::borrow::Cow;

/// The dtypes the plane holds, in `Data`'s order. The `Data` variants, the `elem!` impls and the
/// arms of `plane_dtype!` state the same set; `sample/tests.rs` checks that they agree.
pub const HELD: [DType; 9] = [
    DType::U8,
    DType::I16,
    DType::U16,
    DType::I32,
    DType::F16,
    DType::F32,
    DType::F64,
    DType::C64,
    DType::C128,
];

/// The data of an `Array`, one variant per element type the plane holds.
#[derive(Clone, Debug)]
pub enum Data<'a> {
    U8(Cow<'a, [u8]>),
    I16(Cow<'a, [i16]>),
    U16(Cow<'a, [u16]>),
    I32(Cow<'a, [i32]>),
    F16(Cow<'a, [F16]>),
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
elem!(u8 => U8, i16 => I16, u16 => U16, i32 => I32, F16 => F16, f32 => F32, f64 => F64,
      Complex<f32> => C64, Complex<f64> => C128);

/// Runs `$e` with `$c` bound to the buffer of whichever variant `$d` holds.
macro_rules! each {
    ($d:expr, $c:ident => $e:expr) => {
        match $d {
            Data::U8($c) => $e,
            Data::I16($c) => $e,
            Data::U16($c) => $e,
            Data::I32($c) => $e,
            Data::F16($c) => $e,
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

    pub fn is_borrowed(&self) -> bool {
        each!(&self.data, c => matches!(c, Cow::Borrowed(_)))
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

/// True when the plane holds `dt` (one of [`HELD`]).
pub fn supported(dt: DType) -> bool {
    HELD.contains(&dt)
}
