//! The element types a reader can return, shared by every format and by the binding layer.

use super::error::{Error, Result};

/// The storage byte of a torch bool (`DType::Bool`): any byte reads, 0 is false.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(transparent)]
pub struct BoolByte(pub u8);

/// numpy's type codes without byte order (`descr` of `.npy`), read by `npy.rs` and written by
/// `npy_writer.rs`.
pub const NPY_CODES: [(&str, DType); 14] = [
    ("b1", DType::Bool),
    ("i1", DType::I8),
    ("u1", DType::U8),
    ("i2", DType::I16),
    ("u2", DType::U16),
    ("i4", DType::I32),
    ("u4", DType::U32),
    ("i8", DType::I64),
    ("u8", DType::U64),
    ("f2", DType::F16),
    ("f4", DType::F32),
    ("f8", DType::F64),
    ("c8", DType::C64),
    ("c16", DType::C128),
];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DType {
    Bool,
    I8,
    U8,
    I16,
    U16,
    I32,
    U32,
    I64,
    U64,
    /// IEEE binary16 (`core::half::F16`): a held precision only, never computed in.
    F16,
    /// bfloat16 (`core::half::BF16`), torch's: held by plane images, promoted to float32.
    BF16,
    F32,
    F64,
    C64,
    C128,
}

impl DType {
    pub fn size(self) -> usize {
        match self {
            DType::Bool | DType::I8 | DType::U8 => 1,
            DType::I16 | DType::U16 | DType::F16 | DType::BF16 => 2,
            DType::I32 | DType::U32 | DType::F32 => 4,
            DType::I64 | DType::U64 | DType::F64 | DType::C64 => 8,
            DType::C128 => 16,
        }
    }

    /// The numpy name, without byte order (arrays are returned native-endian).
    pub fn name(self) -> &'static str {
        match self {
            DType::Bool => "bool",
            DType::I8 => "int8",
            DType::U8 => "uint8",
            DType::I16 => "int16",
            DType::U16 => "uint16",
            DType::I32 => "int32",
            DType::U32 => "uint32",
            DType::I64 => "int64",
            DType::U64 => "uint64",
            DType::F16 => "float16",
            DType::BF16 => "bfloat16",
            DType::F32 => "float32",
            DType::F64 => "float64",
            DType::C64 => "complex64",
            DType::C128 => "complex128",
        }
    }

    /// The dtype named `name` (a numpy name, as [`DType::name`] spells it).
    pub fn from_name(name: &str) -> Option<DType> {
        use DType::*;
        [
            Bool, I8, U8, I16, U16, I32, U32, I64, U64, F16, BF16, F32, F64, C64, C128,
        ]
        .into_iter()
        .find(|d| d.name() == name)
    }

    /// The `(min, max)` an integer dtype holds; `None` for bool and the float and complex dtypes.
    pub fn int_range(self) -> Option<(i128, i128)> {
        Some(match self {
            DType::I8 => (i8::MIN.into(), i8::MAX.into()),
            DType::U8 => (0, u8::MAX.into()),
            DType::I16 => (i16::MIN.into(), i16::MAX.into()),
            DType::U16 => (0, u16::MAX.into()),
            DType::I32 => (i32::MIN.into(), i32::MAX.into()),
            DType::U32 => (0, u32::MAX.into()),
            DType::I64 => (i64::MIN.into(), i64::MAX.into()),
            DType::U64 => (0, u64::MAX.into()),
            _ => return None,
        })
    }

    /// torch's spelling, `"torch.float32"`.
    pub fn torch_name(self) -> String {
        format!("torch.{}", self.name())
    }

    /// The `DType` of a torch dtype's `str` (`"torch.float32"`); `None` for a name it does not
    /// know. Callers match the dtypes they hold and treat the rest as unsupported.
    pub fn from_torch_name(name: &str) -> Option<DType> {
        name.strip_prefix("torch.").and_then(DType::from_name)
    }

    pub fn is_complex(self) -> bool {
        matches!(self, DType::C64 | DType::C128)
    }

    /// Bytes per byte-swapped unit: a complex number swaps each of its two parts.
    pub fn swap_unit(self) -> usize {
        match self {
            DType::C64 => 4,
            DType::C128 => 8,
            d => d.size(),
        }
    }
}

/// Runs `$body` with `$T` bound to the element type of `$dt`, for the dtypes the caller lists.
/// An `else` arm takes every dtype not listed; without one the list must be exhaustive.
/// `Bool as bool` overrides a variant's type (default `BoolByte`, the core `F16`, `num_complex`).
// Without the bindings only the tests expand it.
#[cfg_attr(not(feature = "python"), allow(unused_macros, unused_imports))]
macro_rules! for_dtype {
    (@ty Bool) => { __root::core::dtype::BoolByte };
    (@ty I8) => { i8 };
    (@ty U8) => { u8 };
    (@ty I16) => { i16 };
    (@ty U16) => { u16 };
    (@ty I32) => { i32 };
    (@ty U32) => { u32 };
    (@ty I64) => { i64 };
    (@ty U64) => { u64 };
    (@ty F16) => { __root::core::half::F16 };
    (@ty BF16) => { __root::core::half::BF16 };
    (@ty F32) => { f32 };
    (@ty F64) => { f64 };
    (@ty C64) => { ::num_complex::Complex<f32> };
    (@ty C128) => { ::num_complex::Complex<f64> };
    (@ty $v:ident $ty:ty) => { $ty };
    ($dt:expr, $T:ident => $body:expr, [$($v:ident $(as $ty:ty)?),+ $(,)?] $(, else $other:expr)?) => {{
        use $crate as __root; // codespell:ignore
        match $dt {
            $(__root::core::dtype::DType::$v => {
                type $T = __root::core::dtype::for_dtype!(@ty $v $($ty)?);
                $body
            })+
            $(#[allow(unreachable_patterns)] _ => $other,)?
        }
    }};
}
#[cfg_attr(not(feature = "python"), allow(unused_macros, unused_imports))]
pub(in super::super) use for_dtype;

/// Element types a reader decodes into. Every bit pattern is a valid value, so a byte buffer may
/// be viewed as them; `bool` is excluded.
pub trait Sample: Copy + sealed::Sealed {}

mod sealed {
    pub trait Sealed {}
    macro_rules! sample {
        ($($t:ty),*) => { $(impl Sealed for $t {} impl super::Sample for $t {})* };
    }
    sample!(u8, i8, u16, i16, u32, i32, u64, i64, f32, f64, [f64; 2]);
    // The data plane's element types: every bit pattern is a valid value of each.
    sample!(
        super::super::half::F16,
        super::super::half::BF16,
        super::BoolByte
    );
    // Two of `T`, without padding.
    impl<T: super::Sample> Sealed for num_complex::Complex<T> {}
    impl<T: super::Sample> super::Sample for num_complex::Complex<T> {}
    // An element of `N` bytes whatever its dtype, as the byte movers copy it.
    impl<const N: usize> Sealed for [u8; N] {}
    impl<const N: usize> super::Sample for [u8; N] {}
}

/// `bytes` as `n` values of `T`, read-only (the twin of [`cast_mut`]).
pub fn cast<T: Sample>(bytes: &[u8], n: usize) -> Result<&[T]> {
    // SAFETY: as in `cast_mut`.
    let (pre, mid, _) = unsafe { bytes.align_to::<T>() };
    if !pre.is_empty() || mid.len() < n {
        return Err(Error::Value(format!(
            "buffer is not an aligned {} buffer of {n} elements",
            std::any::type_name::<T>()
        )));
    }
    Ok(&mid[..n])
}

/// The bytes of `v`; a `Sample` has no padding.
pub fn as_bytes<T: Sample>(v: &[T]) -> &[u8] {
    // SAFETY: the view covers exactly the initialised memory of `v`.
    unsafe { std::slice::from_raw_parts(v.as_ptr().cast(), std::mem::size_of_val(v)) }
}

/// The bytes of `v`, writable: any bytes written leave a valid `T` (a `Sample`).
pub fn as_bytes_mut<T: Sample>(v: &mut [T]) -> &mut [u8] {
    // SAFETY: as `as_bytes`; every bit pattern is a valid `T`.
    unsafe { std::slice::from_raw_parts_mut(v.as_mut_ptr().cast(), std::mem::size_of_val(v)) }
}

/// `out` as `n` values of `T`. The binding allocates typed arrays, so a misaligned buffer is a bug.
pub fn cast_mut<T: Sample>(out: &mut [u8], n: usize) -> Result<&mut [T]> {
    // SAFETY: `T` is a `Sample`, so any bytes form a valid value; the prefix and length are
    // checked before the slice is used.
    let (pre, mid, _) = unsafe { out.align_to_mut::<T>() };
    if !pre.is_empty() || mid.len() < n {
        return Err(Error::Value(format!(
            "output buffer is not an aligned {} buffer of {n} elements",
            std::any::type_name::<T>()
        )));
    }
    Ok(&mut mid[..n])
}
