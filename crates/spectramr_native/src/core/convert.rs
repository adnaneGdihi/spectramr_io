//! Sample conversion shared by the readers: byte swap (NIfTI, npy, 16-bit PNG) and the NIfTI
//! scale to float32, compiled per instruction set (`multiversion`) and run sequentially (readers
//! run inside forked DataLoader workers; see `scoped_par.rs`). Scaling is
//! `f32(f64(x) * slope + inter)`: two separately rounded f64 ops, never `mul_add`, as `decode`.

use super::dtype::DType;
use multiversion::multiversion;

#[multiversion(targets("x86_64+avx512f+avx512bw", "x86_64+avx2"))]
pub fn swap_in_place(b: &mut [u8], size: usize) {
    match size {
        2 => b
            .as_chunks_mut::<2>()
            .0
            .iter_mut()
            .for_each(|c| c.swap(0, 1)),
        4 => b.as_chunks_mut::<4>().0.iter_mut().for_each(|c| {
            *c = u32::from_ne_bytes(*c).swap_bytes().to_ne_bytes();
        }),
        _ => b.chunks_exact_mut(size).for_each(|c| c.reverse()),
    }
}

macro_rules! scale_fn {
    ($name:ident, $t:ty) => {
        #[multiversion(targets("x86_64+avx512f+avx512bw", "x86_64+avx2"))]
        fn $name(src: &[u8], swap: bool, slope: f64, inter: f64, dst: &mut [f32]) {
            const N: usize = std::mem::size_of::<$t>();
            let it = dst.iter_mut().zip(src.chunks_exact(N));
            if swap {
                it.for_each(|(o, c)| {
                    let v = <$t>::from_ne_bytes(c.try_into().unwrap()).swapped();
                    *o = (v as f64 * slope + inter) as f32;
                });
            } else {
                it.for_each(|(o, c)| {
                    let v = <$t>::from_ne_bytes(c.try_into().unwrap());
                    *o = (v as f64 * slope + inter) as f32;
                });
            }
        }
    };
}

trait Swapped {
    fn swapped(self) -> Self;
}
macro_rules! swap_int { ($($t:ty),*) => { $(impl Swapped for $t { fn swapped(self) -> Self { self.swap_bytes() } })* } }
swap_int!(u8, i8, i16, u16, i32, u32, i64, u64);
impl Swapped for f32 {
    fn swapped(self) -> Self {
        f32::from_bits(self.to_bits().swap_bytes())
    }
}
impl Swapped for f64 {
    fn swapped(self) -> Self {
        f64::from_bits(self.to_bits().swap_bytes())
    }
}

scale_fn!(scale_u8, u8);
scale_fn!(scale_i8, i8);
scale_fn!(scale_i16, i16);
scale_fn!(scale_u16, u16);
scale_fn!(scale_i32, i32);
scale_fn!(scale_u32, u32);
scale_fn!(scale_i64, i64);
scale_fn!(scale_u64, u64);
scale_fn!(scale_f32, f32);
scale_fn!(scale_f64, f64);

/// `dst[i] = f32(f64(src[i]) * slope + inter)` with `src` in the stored dtype and byte order.
pub fn scale_into(dt: DType, src: &[u8], swap: bool, slope: f64, inter: f64, dst: &mut [f32]) {
    let f = match dt {
        DType::U8 => scale_u8,
        DType::I8 => scale_i8,
        DType::I16 => scale_i16,
        DType::U16 => scale_u16,
        DType::I32 => scale_i32,
        DType::U32 => scale_u32,
        DType::I64 => scale_i64,
        DType::U64 => scale_u64,
        DType::F32 => scale_f32,
        DType::F64 => scale_f64,
        DType::Bool | DType::F16 | DType::BF16 | DType::C64 | DType::C128 => {
            unreachable!("no scaled {dt:?} sample type")
        }
    };
    f(src, swap, slope, inter, dst)
}
