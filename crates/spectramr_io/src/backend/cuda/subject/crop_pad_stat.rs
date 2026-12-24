//! The maximum/minimum fill of `Crop` / `Pad` / `CropOrPad` on the device: each item's first NaN
//! or first extreme element (the host's rule), written into the item's fill slot. Its own module,
//! so the subject module's kernel table does not grow with each element type.

use super::Dev;
use crate::backend::cuda::runtime::common::{BLOCK, grid_checked, u};
use crate::backend::cuda::runtime::rt::{Arg, Launch, Module};
use crate::core::dtype::DType;
use crate::core::error::{Error, Result};
use crate::transforms::device::crop_pad::stat_tag;

pub(crate) static MODULE: Module = Module {
    name: "crop_pad_stat.cu",
    source: include_str!("crop_pad_stat.cu"),
    kernels: &[
        "cp_xinit", "cp_x1_u1", "cp_x2_u1", "cp_xf_u1", "cp_x1_u2", "cp_x2_u2", "cp_xf_u2",
        "cp_x1_i1", "cp_x2_i1", "cp_xf_i1", "cp_x1_i2", "cp_x2_i2", "cp_xf_i2", "cp_x1_f2",
        "cp_x2_f2", "cp_xf_f2", "cp_x1_i4", "cp_x2_i4", "cp_xf_i4", "cp_x1_f4", "cp_x2_f4",
        "cp_xf_f4", "cp_x1_i8", "cp_x2_i8", "cp_xf_i8", "cp_x1_f8", "cp_x2_f8", "cp_xf_f8",
    ],
};

/// Each item's maximum (`stat` 1) / minimum (2) element of the `b` items of `per` elements at
/// `x` into its 16-byte fill slot at `fill`; `st` holds 24 bytes of workspace per item.
pub(super) fn extreme(
    dev: &Dev,
    (x, per, b): (u64, usize, usize),
    (dt, stat): (DType, u32),
    st: u64,
    fill: u64,
) -> Result<()> {
    let tag = stat_tag(dt).ok_or_else(|| Error::Unsupported(format!("{dt:?} statistic fill")))?;
    let l = Launch::new(&MODULE, dev.ordinal, dev.l.stream())?;
    let mut a = [Arg::P(st), u(b), Arg::U(stat)];
    l.run("cp_xinit", grid_checked(b)?, BLOCK, &mut a)?;
    let blocks = per.div_ceil(BLOCK as usize).clamp(1, 128) as u32;
    let mut a = [Arg::P(x), Arg::L(per as u64), Arg::P(st), Arg::U(stat)];
    l.run(&format!("cp_x1_{tag}"), (blocks, b as u32), BLOCK, &mut a)?;
    let mut a = [Arg::P(x), Arg::L(per as u64), Arg::P(st)];
    l.run(&format!("cp_x2_{tag}"), (blocks, b as u32), BLOCK, &mut a)?;
    let mut a = [
        Arg::P(x),
        Arg::L(per as u64),
        Arg::P(st),
        u(b),
        Arg::P(fill),
    ];
    l.run(&format!("cp_xf_{tag}"), grid_checked(b)?, BLOCK, &mut a)
}
