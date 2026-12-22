//! Sample conversion shared by the readers: byte swap (NIfTI, npy, 16-bit PNG) and the NIfTI
//! scale to float32 on `cast_kernel`, run sequentially (readers run inside forked DataLoader
//! workers; see `scoped_par.rs`). Scaling is `f32(f64(x) * slope + inter)`: two separately
//! rounded f64 ops, never `mul_add`, as `decode`.

use super::cast_kernel::cast_bytes;
use super::dtype::DType;
use super::error::{Error, Result};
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

/// `dst[i] = f32(f64(src[i]) * slope + inter)` with `src` in the stored dtype and byte order.
pub fn scale_into(
    dt: DType,
    src: &[u8],
    swap: bool,
    slope: f64,
    inter: f64,
    dst: &mut [f32],
) -> Result<()> {
    let affine = Some((slope, inter));
    super::super::by_src!(dt, S => {
        cast_bytes::<S, f32>(src, swap, dst, (0, 0), affine);
        Ok(())
    }, _ => Err(Error::Value(format!("internal: no scaled read of {dt:?}"))))
}
