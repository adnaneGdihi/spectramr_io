//! `F.interpolate(mode="area")` on CUDA tensors (`--features cuda`): torch owns both buffers and
//! the stream; this enqueues `area.cu` and never synchronises, allocates or copies to the host.
//! The window of each output is `kernels::interp::area`'s, summed and divided in the same order
//! with explicit-rounding intrinsics, so the device result equals the host's bit for bit.

use crate::backend::cuda::runtime::rt::{Arg, Launch, Module};
use crate::core::dtype::DType;
use crate::core::error::{Error, Result};

pub static MODULE: Module = Module {
    name: "area.cu",
    source: concat!(
        include_str!("../runtime/fconst.cuh"),
        include_str!("area.cu")
    ),
    kernels: &["area_f32", "area_f64"],
};

const BLOCK: u32 = 256;
const MAX_BLOCKS: u64 = 1 << 16;

fn u(v: usize, what: &str) -> Result<Arg> {
    u32::try_from(v).map(Arg::U).map_err(|_| {
        Error::Value(format!(
            "{what} = {v} exceeds the device kernel's u32 range"
        ))
    })
}

/// The device volume at `x` (`planes * [z, y, w]`) averaged into the one at `out`
/// (`planes * [zo, yo, wo]`), float32 or float64.
pub fn area(
    (ordinal, stream): (i32, u64),
    (x, out): (u64, u64),
    dtype: DType,
    planes: usize,
    [z, y, w]: [usize; 3],
    [zo, yo, wo]: [usize; 3],
) -> Result<()> {
    let name = match dtype {
        DType::F32 => "area_f32",
        DType::F64 => "area_f64",
        d => {
            return Err(Error::Unsupported(format!(
                "resample:area on {d:?}; the device kernel takes float32 or float64"
            )));
        }
    };
    if z * y * w == 0 {
        return Err(Error::Value("area: an empty input volume".into()));
    }
    let total = (planes * zo * yo * wo) as u64;
    if total == 0 {
        return Ok(());
    }
    let mut args = vec![Arg::P(x), Arg::P(out)];
    for (n, what) in [
        (z, "z"),
        (y, "y"),
        (w, "x"),
        (zo, "zo"),
        (yo, "yo"),
        (wo, "xo"),
    ] {
        args.push(u(n, what)?);
    }
    args.push(Arg::L(total));
    let blocks = total.div_ceil(u64::from(BLOCK)).clamp(1, MAX_BLOCKS) as u32;
    Launch::new(&MODULE, ordinal, stream)?.run(name, (blocks, 1), BLOCK, &mut args)
}
