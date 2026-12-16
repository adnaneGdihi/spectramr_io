//! The one element-cast kernel: a typed source chunk, an optional `x as f64 * a + b` (numpy's two
//! roundings, never `mul_add`), then the target: `as` for float32, numpy's rounding for float16,
//! and for int16/uint16 a clip in the source's type, half-to-even by adding and removing 1.5 * 2^p,
//! and a saturating `as i32`. One monomorphised branch-free loop per (source, target) pair,
//! compiled per instruction set. The output cast (`sample/cast_output.rs`) and the NIfTI reader's
//! scale (`convert::scale_into`) both run on it.
//!
//! Peak memory: one `SCRATCH` of source elements on the stack when the bytes must be realigned or
//! swapped. No threads.

use super::convert::swap_in_place;
use super::half::F16;
use multiversion::multiversion;

/// Source elements realigned or swapped at a time.
const SCRATCH: usize = 1024;

/// A source element type the kernel takes.
pub trait Src: Copy + Default + Send + Sync {
    fn to_f64(self) -> f64;
    fn to_f32(self) -> f32;
    /// numpy's float16 cast (`sample/cast.rs::ToFloat::f16_torch` rounds f64 through f32).
    fn to_f16_numpy(self) -> F16;
    /// The value clipped to `[lo, hi]` and rounded half to even, and whether it was NaN.
    fn to_int(self, lo: i32, hi: i32) -> (i32, bool);
}

macro_rules! int_src {
    ($($t:ty),*) => {$(
        impl Src for $t {
            #[inline(always)]
            fn to_f64(self) -> f64 {
                self as f64
            }
            #[inline(always)]
            fn to_f32(self) -> f32 {
                self as f32
            }
            #[inline(always)]
            fn to_f16_numpy(self) -> F16 {
                F16::from_f32(self as f32)
            }
            #[inline(always)]
            fn to_int(self, lo: i32, hi: i32) -> (i32, bool) {
                // A bound past the source range is dropped (numpy's `_clip`): saturate it.
                let fit = |b: i32| (b as i128).clamp(<$t>::MIN as i128, <$t>::MAX as i128) as $t;
                let (l, h) = (fit(lo), fit(hi));
                let c = if self < l { l } else if self > h { h } else { self };
                (c as i32, false)
            }
        }
    )*};
}
int_src!(i8, u8, i16, u16, i32, u32, i64, u64);

macro_rules! float_src {
    ($($t:ty => $rne:expr, $f16:path),*) => {$(
        impl Src for $t {
            #[inline(always)]
            fn to_f64(self) -> f64 {
                self as f64
            }
            #[inline(always)]
            fn to_f32(self) -> f32 {
                self as f32
            }
            #[inline(always)]
            fn to_f16_numpy(self) -> F16 {
                $f16(self)
            }
            #[inline(always)]
            fn to_int(self, lo: i32, hi: i32) -> (i32, bool) {
                let (l, h) = (lo as $t, hi as $t);
                // Comparisons, not `max`/`min`, so the loop vectorises; NaN passes through both.
                let c = if self < l { l } else { self };
                let c = if c > h { h } else { c };
                (((c + $rne) - $rne) as i32, self.is_nan())
            }
        }
    )*};
}
float_src!(f32 => 12_582_912.0f32, F16::from_f32_numpy, f64 => 6_755_399_441_055_744.0f64, F16::from_f64_numpy);

/// `OutputDtype` (`config/schemas/data/outputs.py`), in the order the owner lists it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Target {
    F16,
    F32,
    /// Not in `ALL`: the output cast does not offer it; the NIfTI reader's `dtype="float64"` does.
    F64,
    I16,
    U16,
}

impl Target {
    pub const ALL: [Target; 4] = [Target::F16, Target::F32, Target::I16, Target::U16];

    pub fn name(self) -> &'static str {
        match self {
            Target::F16 => "float16",
            Target::F32 => "float32",
            Target::F64 => "float64",
            Target::I16 => "int16",
            Target::U16 => "uint16",
        }
    }

    pub fn of(name: &str) -> Option<Target> {
        Target::ALL.into_iter().find(|t| t.name() == name)
    }

    /// `(lo, hi)` of an integer target, `None` for a float one.
    pub fn bounds(self) -> Option<(i128, i128)> {
        match self {
            Target::I16 => Some((i16::MIN.into(), i16::MAX.into())),
            Target::U16 => Some((0, u16::MAX.into())),
            Target::F16 | Target::F32 | Target::F64 => None,
        }
    }
}

/// A target element type.
pub trait Dst: Copy + Default + Send {
    const TARGET: Target;
    fn of<S: Src>(s: S, lo: i32, hi: i32) -> (Self, bool);
}

impl Dst for f32 {
    const TARGET: Target = Target::F32;
    #[inline(always)]
    fn of<S: Src>(s: S, _: i32, _: i32) -> (Self, bool) {
        (s.to_f32(), false)
    }
}

impl Dst for f64 {
    const TARGET: Target = Target::F64;
    #[inline(always)]
    fn of<S: Src>(s: S, _: i32, _: i32) -> (Self, bool) {
        (s.to_f64(), false)
    }
}

impl Dst for F16 {
    const TARGET: Target = Target::F16;
    #[inline(always)]
    fn of<S: Src>(s: S, _: i32, _: i32) -> (Self, bool) {
        (s.to_f16_numpy(), false)
    }
}

impl Dst for i16 {
    const TARGET: Target = Target::I16;
    #[inline(always)]
    fn of<S: Src>(s: S, lo: i32, hi: i32) -> (Self, bool) {
        let (v, n) = s.to_int(lo, hi);
        (v as i16, n)
    }
}

impl Dst for u16 {
    const TARGET: Target = Target::U16;
    #[inline(always)]
    fn of<S: Src>(s: S, lo: i32, hi: i32) -> (Self, bool) {
        let (v, n) = s.to_int(lo, hi);
        (v as u16, n)
    }
}

#[multiversion(targets("x86_64+avx512f+avx512vl", "x86_64+avx2+fma"))]
fn chunk<S: Src, T: Src, D: Dst, F: Fn(S) -> T>(
    src: &[S],
    dst: &mut [D],
    lo: i32,
    hi: i32,
    pre: F,
) -> bool {
    let mut nan = false;
    for (o, &x) in dst.iter_mut().zip(src) {
        let (v, n) = D::of(pre(x), lo, hi);
        *o = v;
        nan |= n;
    }
    nan
}

/// `dst[i]` from `src[i]` (`affine` first when set); returns whether any value was NaN.
#[inline]
pub fn cast<S: Src, D: Dst>(
    src: &[S],
    dst: &mut [D],
    (lo, hi): (i32, i32),
    affine: Option<(f64, f64)>,
) -> bool {
    match affine {
        None => chunk(src, dst, lo, hi, |x| x),
        Some((a, b)) => chunk(src, dst, lo, hi, |x: S| x.to_f64() * a + b),
    }
}

/// `bytes` as `&[S]` when aligned for `S`.
pub fn typed<S: Src>(bytes: &[u8]) -> Option<&[S]> {
    let (size, ptr) = (std::mem::size_of::<S>(), bytes.as_ptr());
    if !(ptr as usize).is_multiple_of(std::mem::align_of::<S>()) {
        return None;
    }
    // SAFETY: `ptr` is aligned for `S`, the slice covers `len / size` whole elements of `bytes`
    // (borrowed for the same lifetime), and every bit pattern is a valid integer or float.
    Some(unsafe { std::slice::from_raw_parts(ptr.cast::<S>(), bytes.len() / size) })
}

/// [`cast`] of `S` elements stored in `bytes` (byte-swapped when `swap`, any alignment).
pub fn cast_bytes<S: Src, D: Dst>(
    bytes: &[u8],
    swap: bool,
    dst: &mut [D],
    bounds: (i32, i32),
    affine: Option<(f64, f64)>,
) -> bool {
    let size = std::mem::size_of::<S>();
    // The shorter of the two, as a `zip` would: never a slice past either end.
    let n = dst.len().min(bytes.len() / size);
    let (dst, bytes) = (&mut dst[..n], &bytes[..n * size]);
    if !swap && let Some(s) = typed::<S>(bytes) {
        return cast(s, dst, bounds, affine);
    }
    let mut scratch = [S::default(); SCRATCH];
    let mut nan = false;
    for (d, b) in dst.chunks_mut(SCRATCH).zip(bytes.chunks(SCRATCH * size)) {
        let s = &mut scratch[..d.len()];
        // SAFETY: `s` is `d.len() * size == b.len()` writable bytes of plain numbers.
        let raw = unsafe { std::slice::from_raw_parts_mut(s.as_mut_ptr().cast::<u8>(), b.len()) };
        raw.copy_from_slice(b);
        if swap {
            swap_in_place(raw, size);
        }
        nan |= cast(s, d, bounds, affine);
    }
    nan
}

/// Run `$body` with `$S` the Rust type of a real numeric `DType` the kernel takes, else `$other`;
/// the caller has `DType` in scope.
#[macro_export]
macro_rules! by_src {
    ($dt:expr, $S:ident => $body:expr, _ => $other:expr) => {{
        match $dt {
            DType::I8 => {
                type $S = i8;
                $body
            }
            DType::U8 => {
                type $S = u8;
                $body
            }
            DType::I16 => {
                type $S = i16;
                $body
            }
            DType::U16 => {
                type $S = u16;
                $body
            }
            DType::I32 => {
                type $S = i32;
                $body
            }
            DType::U32 => {
                type $S = u32;
                $body
            }
            DType::I64 => {
                type $S = i64;
                $body
            }
            DType::U64 => {
                type $S = u64;
                $body
            }
            DType::F32 => {
                type $S = f32;
                $body
            }
            DType::F64 => {
                type $S = f64;
                $body
            }
            _ => $other,
        }
    }};
}
