//! `Array`: one dtype-tagged, C-contiguous buffer, owned, borrowed, or shared (`array/shared.rs`).
//!
//! Strides policy: C-contiguous only. An `Array` has no stride field; `strides()` is derived from
//! the shape, and the binding refuses a non-C-contiguous numpy array instead of copying it. A
//! kernel that needs another order permutes into a new buffer (`kernels::math::permute`).
//! Shapes are checked once at construction: the element count and the byte size are computed
//! with checked arithmetic, so a shape from a file or a caller cannot overflow later.

use super::super::core::dtype::DType;
use super::super::core::dtype::Sample;
use super::super::core::error::{Error, Result};
use super::super::core::half::{BF16, F16};
use super::super::core::limits::try_zeroed;
use super::super::core::shape::{c_strides, numel};
use num_complex::Complex;
use std::borrow::Cow;

/// The dtypes the plane holds, in `Data`'s order. The `Data` variants, the `elem!` impls and
/// [`Array::zeros_of`] state the same set, and `plane_dtype!` all but bfloat16 (numpy names no
/// bfloat16); `sample/tests.rs` checks that they agree.
pub const HELD: [DType; 14] = [
    DType::I8,
    DType::U8,
    DType::I16,
    DType::U16,
    DType::I32,
    DType::U32,
    DType::I64,
    DType::U64,
    DType::F16,
    DType::BF16,
    DType::F32,
    DType::F64,
    DType::C64,
    DType::C128,
];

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

// Byte views and dtype-dispatched construction (the macro above is in scope there).
mod bytes;
// One immutable buffer several arrays read (a dataset link kept through the stages).
mod shared;
mod spare;

fn dtype_of<T: PlaneElem>(_: &[T]) -> DType {
    T::DTYPE
}

/// Binds `$T` to the element type of a plane `DType` that numpy also names ([`HELD`] without
/// bfloat16); other dtypes take the `else` arm.
#[cfg_attr(not(feature = "python"), allow(unused_macros, unused_imports))]
macro_rules! plane_dtype {
    ($dt:expr, $T:ident => $body:expr, else $other:expr) => {
        {
            use $crate::core::dtype::for_dtype; // codespell:ignore
            for_dtype!($dt, $T => $body, [I8, U8, I16, U16, I32, U32, I64, U64, F16, F32, F64, C64, C128], else $other)
        }
    };
}
#[cfg_attr(not(feature = "python"), allow(unused_macros, unused_imports))]
pub(in super::super) use plane_dtype;

#[derive(Clone, Debug)]
pub struct Array<'a> {
    shape: Vec<usize>,
    data: Data<'a>,
    /// The buffer `data` borrows when the array is shared (`array/shared.rs`).
    keep: Option<std::sync::Arc<Data<'static>>>,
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
            keep: None,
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

    /// Zero-filled, of this array's shape and dtype; the allocation is zeroed lazily by the OS, so
    /// an array nobody reads costs no resident memory.
    pub fn zeros_like(&self) -> Result<Array<'static>> {
        fn of<T: PlaneElem>(shape: &[usize], _: &[T]) -> Result<Array<'static>> {
            Array::zeros::<T>(shape)
        }
        each!(&self.data, c => of(&self.shape, &c[..]))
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

    /// Whether the array views memory it does not own (a lifted tensor); a shared array owns
    /// its buffer with its siblings and is not borrowed.
    pub fn is_borrowed(&self) -> bool {
        self.keep.is_none() && each!(&self.data, c => matches!(c, Cow::Borrowed(_)))
    }

    /// The data; a shared array's is moved out when no sibling is left, else copied.
    pub fn into_data(self) -> Data<'a> {
        match self.keep {
            Some(_) => self.unshared().data,
            None => self.data,
        }
    }

    pub fn data(&self) -> &Data<'a> {
        &self.data
    }

    /// The elements as `T`; a TypeError when the dtype is another.
    pub fn view<T: PlaneElem>(&self) -> Result<&[T]> {
        T::peek(&self.data).ok_or_else(|| self.wrong(T::DTYPE))
    }

    /// Mutable elements of an owned array; a borrowed or shared one is read-only and refuses.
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

    /// Every NaN of an owned float, half or complex array made the canonical one
    /// ([`crate::kernels::math::canon`]); other dtypes and borrowed arrays are left as they are.
    pub fn canonical_nan(&mut self) {
        use crate::kernels::math::canon::{self, canonical_nan as c};
        match self.dtype() {
            DType::F32 => self.view_mut::<f32>().map(c).unwrap_or(()),
            DType::F64 => self.view_mut::<f64>().map(c).unwrap_or(()),
            DType::C64 => self.view_mut::<Complex<f32>>().map(c).unwrap_or(()),
            DType::C128 => self.view_mut::<Complex<f64>>().map(c).unwrap_or(()),
            DType::F16 => (self.view_mut::<F16>().into_iter())
                .for_each(|v| v.iter_mut().for_each(|h| *h = canon::canon_f16(*h))),
            DType::BF16 => (self.view_mut::<BF16>().into_iter())
                .for_each(|v| v.iter_mut().for_each(|h| *h = canon::canon_bf16(*h))),
            _ => (),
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
        if self.keep.is_some() {
            return self.unshared();
        }
        let data = each!(self.data, c => PlaneElem::wrap(Cow::Owned(c.into_owned())));
        Array {
            shape: self.shape,
            data,
            keep: None,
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
