//! Sliding-window gather and overlap-add on CUDA tensors (`--features cuda`): torch owns every
//! buffer and the stream; this enqueues `window.cu` and never synchronises, allocates or copies
//! the volume to the host. The plan, the dtype pairs and the weights' divisors come from
//! `kernels::window`, so the device places, weights and blends exactly as the host does.
//!
//! Each voxel's arithmetic matches the host bit for bit (one thread per voxel, windows in
//! visiting order, explicit-rounding intrinsics). The Gaussian differs from the host's by the
//! division: the device multiplies by the float32 reciprocal of the divisor and calls the
//! correctly rounded `exp_f32`, where the host divides and calls libm's `expf`.

use crate::backend::cuda::runtime::rt::{Arg, Launch, Module};
use crate::core::dtype::DType;
use crate::core::error::{Error, Result};
use crate::kernels::window::{Blend, Plan, norm_name, pair};

pub(crate) static MODULE: Module = Module {
    name: "window.cu",
    source: concat!(
        include_str!("../runtime/fconst.cuh"),
        include_str!("../runtime/hypot.cu"),
        include_str!("../runtime/powpos.cu"),
        include_str!("window.cu")
    ),
    kernels: &[
        "sw_extract_1",
        "sw_extract_2",
        "sw_extract_4",
        "sw_extract_8",
        "sw_extract_16",
        "sw_weight",
        "sw_acc_f32_f32",
        "sw_acc_f64_f64",
        "sw_acc_f32_f64",
        "sw_acc_c64_c64",
        "sw_acc_c128_c128",
        "sw_acc_f16_f16",
        "sw_acc_f32_f16",
        "sw_fin_f32",
        "sw_fin_f64",
        "sw_fin_c64",
        "sw_fin_c128",
    ],
};

const BLOCK: u32 = 256;
const MAX_BLOCKS: u64 = 1 << 16;

/// A `u32` kernel argument, raising above `u32::MAX` instead of wrapping.
fn u(v: usize, what: &str) -> Result<Arg> {
    u32::try_from(v).map(Arg::U).map_err(|_| {
        Error::Value(format!(
            "{what} = {v} exceeds the device kernels' u32 range"
        ))
    })
}

fn blocks(total: u64) -> (u32, u32) {
    (
        total.div_ceil(u64::from(BLOCK)).clamp(1, MAX_BLOCKS) as u32,
        1,
    )
}

/// The geometry arguments every kernel takes after its pointers.
fn geo(plan: &Plan) -> Result<Vec<Arg>> {
    let mut v = Vec::with_capacity(12);
    for (what, a) in [
        ("size", plan.size),
        ("roi", plan.roi),
        ("stride", plan.stride),
        ("windows", plan.counts),
    ] {
        for n in a {
            v.push(u(n, what)?);
        }
    }
    Ok(v)
}

/// Windows `first .. first + count` of the `(B, C, *size)` device volume at `x` into the
/// `(count * B, C, *roi)` device batch at `out`, `itemsize`-byte elements.
pub fn extract(
    plan: &Plan,
    (ordinal, stream): (i32, u64),
    (x, out): (u64, u64),
    itemsize: usize,
    [b, c]: [usize; 2],
    (first, count): (usize, usize),
) -> Result<()> {
    plan.check_range(first, count)?;
    let name = match itemsize {
        1 => "sw_extract_1",
        2 => "sw_extract_2",
        4 => "sw_extract_4",
        8 => "sw_extract_8",
        16 => "sw_extract_16",
        n => {
            return Err(Error::Unsupported(format!(
                "window gather of {n}-byte elements; it moves 1, 2, 4, 8 or 16-byte elements"
            )));
        }
    };
    let total = (count * b * c * plan.window_voxels()) as u64;
    if total == 0 {
        return Ok(());
    }
    let mut args = vec![Arg::P(x), Arg::P(out)];
    args.extend(geo(plan)?);
    args.extend([
        u(plan.edge.code() as usize, "edge")?,
        u(b, "batch")?,
        u(c, "channels")?,
    ]);
    args.extend([u(first, "first window")?, Arg::L(total)]);
    Launch::new(&MODULE, ordinal, stream)?.run(name, blocks(total), BLOCK, &mut args)
}

/// The `roi` float32 window weight into the device tensor at `out`.
pub fn weight(plan: &Plan, blend: Blend, (ordinal, stream): (i32, u64), out: u64) -> Result<()> {
    let inv = plan.roi.map(|p| 1.0f32 / Plan::gaussian_divisor(p));
    let half = plan.roi.map(|p| ((p as f64 - 1.0) / 2.0) as f32);
    let mut args = vec![Arg::P(out)];
    for p in plan.roi {
        args.push(u(p, "roi")?);
    }
    args.extend(inv.map(Arg::F));
    args.extend(half.map(Arg::F));
    args.push(Arg::U(u32::from(blend == Blend::Gaussian)));
    let total = plan.window_voxels() as u64;
    Launch::new(&MODULE, ordinal, stream)?.run("sw_weight", blocks(total), BLOCK, &mut args)
}

/// Blend the device predictions at `pred` (`(count * B, C, *roi)`, dtype `dtypes.1`) of windows
/// `first .. first + count` into the device accumulator at `acc` (`(B, C, *size)`, `dtypes.0`)
/// with the device weight at `weight`. Only the chunk's bounding box is launched.
pub fn accumulate(
    plan: &Plan,
    (ordinal, stream): (i32, u64),
    (acc, pred, weight): (u64, u64, u64),
    dtypes: (DType, DType),
    [b, c]: [usize; 2],
    (first, count): (usize, usize),
) -> Result<()> {
    plan.check_range(first, count)?;
    let name = format!("sw_acc_{}", pair(dtypes.0, dtypes.1)?);
    let (lo, hi) = plan.bbox(first, count);
    let ext = [0, 1, 2].map(|a| hi[a] - lo[a]);
    let total = (b * c * ext.iter().product::<usize>()) as u64;
    if total == 0 || count == 0 {
        return Ok(());
    }
    let mut args = vec![Arg::P(acc), Arg::P(pred), Arg::P(weight)];
    args.extend(geo(plan)?);
    args.extend([u(b, "batch")?, u(c, "channels")?, u(first, "first window")?]);
    args.push(u(count, "windows")?);
    for v in lo.into_iter().chain(ext) {
        args.push(u(v, "box")?);
    }
    Launch::new(&MODULE, ordinal, stream)?.run(&name, blocks(total), BLOCK, &mut args)
}

/// `acc /= max(count, 1e-8)` in place over `planes` `(b, c)` volumes of dtype `acc_dtype`.
pub fn finish(
    plan: &Plan,
    (ordinal, stream): (i32, u64),
    (acc, weight): (u64, u64),
    acc_dtype: DType,
    planes: usize,
) -> Result<()> {
    let name = format!("sw_fin_{}", norm_name(acc_dtype)?);
    let total = (planes * plan.voxels()) as u64;
    if total == 0 {
        return Ok(());
    }
    let mut args = vec![Arg::P(acc), Arg::P(weight)];
    args.extend(geo(plan)?);
    args.push(Arg::L(planes as u64));
    Launch::new(&MODULE, ordinal, stream)?.run(&name, blocks(total), BLOCK, &mut args)
}
