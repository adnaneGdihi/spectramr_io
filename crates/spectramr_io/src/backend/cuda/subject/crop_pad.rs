//! The body of `Crop` / `Pad` / `CropOrPad` (`transforms::device::crop_pad`): the maps and
//! fills uploaded once, a maximum/minimum fill taken from the device min/max of each item, and
//! one gather per key.

use super::{Buffers, Dev, aligned};
use crate::backend::cuda::runtime::rt::Arg;
use crate::core::error::{Error, Result};
use crate::transforms::device::crop_pad::stat_tag;
use crate::transforms::device::{Call, Plan, image5, input};

const BLOCK: u32 = 256;

pub(super) fn bytes(p: &Plan, call: &Call) -> Result<usize> {
    let b = image5(call.name, call.image, input(call, call.image)?)?[0];
    let stat = if p.params[3] != 0.0 {
        aligned(24 * b)
    } else {
        0
    };
    Ok(aligned(p.tables.len()) + stat)
}

pub(super) fn run(dev: &Dev, p: &Plan, call: &Call, bufs: &Buffers) -> Result<()> {
    let [ox, oy, oz] = [p.params[0], p.params[1], p.params[2]].map(|v| v as usize);
    let stat = p.params[3] as u32;
    let maps = dev.at(0);
    dev.l.upload(maps, &p.tables)?;
    let b = image5(call.name, call.image, input(call, call.image)?)?[0];
    let fills = maps + (4 * b * (ox + oy + oz)) as u64;
    let st = dev.at(aligned(p.tables.len()));
    let ovox = ox * oy * oz;
    for (j, key) in p.reads.iter().enumerate() {
        let t = input(call, key)?;
        let [_, c, nx, ny, nz] = image5(call.name, key, t)?;
        let fill = fills + (8 * b * j) as u64;
        if stat != 0 {
            extreme(
                dev,
                (bufs.inputs[j], c * nx * ny * nz, b),
                (t.dtype, stat),
                st,
                fill,
            )?;
        }
        let rows = u32::try_from(b * c).ok().filter(|&r| r < 65536);
        let blocks = u32::try_from(ovox.div_ceil(BLOCK as usize)).ok();
        let (Some(rows), Some(blocks)) = (rows, blocks) else {
            return Err(Error::Unsupported(format!(
                "{}: {ovox} voxels by {} rows exceed one gather launch",
                call.name,
                b * c
            )));
        };
        let u = |v: usize| Arg::U(v as u32);
        let mut a = [
            Arg::P(bufs.inputs[j]),
            Arg::P(bufs.outputs[j]),
            Arg::P(maps),
            Arg::P(fill),
            u(c),
            u(nx),
            u(ny),
            u(nz),
            u(ox),
            u(oy),
            u(oz),
        ];
        let name = match t.dtype.size() {
            1 => "cp_gather1",
            2 => "cp_gather2",
            4 => "cp_gather4",
            _ => "cp_gather8",
        };
        dev.l.run(name, (blocks.max(1), rows), BLOCK, &mut a)?;
    }
    Ok(())
}

/// Each item's maximum/minimum element into its fill slot (`st`: 24 bytes per item).
fn extreme(
    dev: &Dev,
    (x, per, b): (u64, usize, usize),
    (dt, stat): (crate::core::dtype::DType, u32),
    st: u64,
    fill: u64,
) -> Result<()> {
    let tag = stat_tag(dt).ok_or_else(|| Error::Unsupported(format!("{dt:?} statistic fill")))?;
    let mut a = [Arg::P(st), Arg::U(b as u32), Arg::U(stat)];
    dev.run("cp_xinit", b, &mut a)?;
    let blocks = per.div_ceil(BLOCK as usize).clamp(1, 128) as u32;
    let mut a = [Arg::P(x), Arg::L(per as u64), Arg::P(st), Arg::U(stat)];
    dev.l
        .run(&format!("cp_x1_{tag}"), (blocks, b as u32), BLOCK, &mut a)?;
    let mut a = [Arg::P(x), Arg::L(per as u64), Arg::P(st)];
    dev.l
        .run(&format!("cp_x2_{tag}"), (blocks, b as u32), BLOCK, &mut a)?;
    let mut a = [
        Arg::P(x),
        Arg::L(per as u64),
        Arg::P(st),
        Arg::U(b as u32),
        Arg::P(fill),
    ];
    dev.run(&format!("cp_xf_{tag}"), b, &mut a)
}
