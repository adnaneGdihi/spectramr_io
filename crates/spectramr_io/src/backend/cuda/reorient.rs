//! Reorient-to-RAS on a CUDA tensor (`--features cuda`): the host's `Gather` run as one NVRTC
//! gather kernel per call, batched over the leading dims, enqueued on torch's stream. torch owns
//! both buffers; nothing is allocated, copied to the host or synchronised here.

use crate::backend::cuda::runtime::common::u;
use crate::backend::cuda::runtime::rt::{Arg, Launch, Module};
use crate::core::error::{Error, Result};
use crate::core::reorient::Gather;

pub(crate) static MODULE: Module = Module {
    name: "reorient.cu",
    source: include_str!("reorient.cu"),
    kernels: &[
        "reorient_1_32",
        "reorient_2_32",
        "reorient_4_32",
        "reorient_8_32",
        "reorient_16_32",
        "reorient_1_64",
        "reorient_2_64",
        "reorient_4_64",
        "reorient_8_64",
        "reorient_16_64",
    ],
};

const BLOCK: u32 = 256;
/// Grid cap: the kernel strides over the rest, and `blocks * BLOCK` stays far below 2^32.
const MAX_BLOCKS: usize = 1 << 21;

/// `dst = gather(src)` for `g.len()` elements of `elem` bytes, on `device`'s `stream`.
pub fn reorient(
    g: &Gather,
    elem: usize,
    (device, stream): (i32, u64),
    src: u64,
    dst: u64,
) -> Result<()> {
    if !matches!(elem, 1 | 2 | 4 | 8 | 16) {
        return Err(Error::Value(format!(
            "elem must be 1, 2, 4, 8 or 16 bytes, got {elem}"
        )));
    }
    let bytes = (g.len() * elem) as u64;
    let align = elem.min(8) as u64;
    if !src.is_multiple_of(align) || !dst.is_multiple_of(align) {
        return Err(Error::Value(format!(
            "reorient buffers must be {align}-byte aligned, got {src:#x} and {dst:#x}"
        )));
    }
    if src < dst + bytes && dst < src + bytes {
        return Err(Error::Value(
            "reorient writes dst while it reads src; the buffers overlap".into(),
        ));
    }
    if g.is_empty() {
        return Ok(());
    }
    let l = Launch::new(&MODULE, device, stream)?;
    let total = g.len();
    let blocks = total.div_ceil(BLOCK as usize).min(MAX_BLOCKS) as u32;
    let [n0, n1, n2] = g.dims;
    let [t0, t1, t2] = g.strides;
    let (vol, base) = (g.vol as isize, g.base);
    if total <= i32::MAX as usize {
        let s = |v: isize| Arg::U(v as i32 as u32);
        let mut a = [
            Arg::P(src),
            Arg::P(dst),
            u(total),
            u(n0),
            u(n1),
            u(n2),
            s(vol),
            s(base),
            s(t0),
            s(t1),
            s(t2),
        ];
        l.run(&format!("reorient_{elem}_32"), (blocks, 1), BLOCK, &mut a)
    } else {
        let u = |v: usize| Arg::L(v as u64);
        let s = |v: isize| Arg::L(v as u64);
        let mut a = [
            Arg::P(src),
            Arg::P(dst),
            u(total),
            u(n0),
            u(n1),
            u(n2),
            s(vol),
            s(base),
            s(t0),
            s(t1),
            s(t2),
        ];
        l.run(&format!("reorient_{elem}_64"), (blocks, 1), BLOCK, &mut a)
    }
}
