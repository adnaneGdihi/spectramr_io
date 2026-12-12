//! The gather body of `Crop` / `Pad` / `CropOrPad` / `CentredFit` (`transforms::device`): maps
//! and fills uploaded once, a maximum/minimum fill taken on the device from each item's first
//! NaN or first extreme element, then one gather per key.
//!
//! Plan tables: per item `ox + oy + oz` int32 maps; with `params[4] = oc > 0`, per item `oc`
//! int32 channel maps; padding to 16 bytes; then per key and item a 16-byte fill; then, from
//! byte `params[5]`, the moved affines copied over the outputs after the gathered keys.

use super::{Buffers, Dev, SizeCtx, aligned};
use crate::backend::cuda::runtime::common::u;
use crate::backend::cuda::runtime::rt::Arg;
use crate::core::dtype::DType;
use crate::core::error::{Error, Result};
use crate::transforms::device::crop_pad::stat_tag;
use crate::transforms::device::{Call, Plan, batch, image5, input};

use crate::backend::cuda::runtime::common::BLOCK;

/// A `CentredFit` array's shape as `[B, C, X, Y, Z]`, its axes after the batch left-padded
/// with 1s (an image key of `Crop`/`Pad` takes `image5`'s `Z = 1` instead).
fn dims5(shape: &[usize]) -> Result<[usize; 5]> {
    let n = shape.len();
    if !(2..=5).contains(&n) {
        return Err(Error::Unsupported(format!(
            "a gather of shape {shape:?}: the device takes 1 to 4 axes after the batch"
        )));
    }
    let mut d = [1usize; 5];
    d[0] = shape[0];
    d[5 - (n - 1)..].copy_from_slice(&shape[1..]);
    Ok(d)
}

pub(super) fn bytes(p: &Plan, call: &Call, _: &SizeCtx) -> Result<usize> {
    let stat = if p.params[3] != 0.0 {
        aligned(24 * batch(call)?)
    } else {
        0
    };
    Ok(aligned(p.tables.len()) + stat)
}

pub(super) fn run(dev: &Dev, p: &Plan, call: &Call, bufs: &Buffers) -> Result<()> {
    let [ox, oy, oz] = [p.params[0], p.params[1], p.params[2]].map(|v| v as usize);
    let stat = p.params[3] as u32;
    let oc = p.params.get(4).map_or(0, |&v| v as usize);
    let b = batch(call)?;
    let maps = dev.at(0);
    dev.l.upload(maps, &p.tables)?;
    let cmap = if oc > 0 {
        maps + (4 * b * (ox + oy + oz)) as u64
    } else {
        0
    };
    let fills = maps + (4 * b * (ox + oy + oz + oc)).div_ceil(16) as u64 * 16;
    let st = dev.at(aligned(p.tables.len()));
    for (j, key) in p.reads.iter().enumerate() {
        let t = input(call, key)?;
        let [_, c, nx, ny, nz] = if oc > 0 {
            dims5(&t.shape)?
        } else {
            image5(call.name, key, t)?
        };
        let fill = fills + (16 * b * j) as u64;
        if stat != 0 {
            let seg = (bufs.inputs[j], c * nx * ny * nz, b);
            extreme(dev, seg, (t.dtype, stat), st, fill)?;
        }
        let rc = if oc > 0 { oc } else { c };
        let io = (bufs.inputs[j], bufs.outputs[j]);
        let d = [b, c, nx, ny, nz, rc];
        gather(
            (dev, call.name),
            io,
            (maps, cmap, fill),
            d,
            [ox, oy, oz],
            t.dtype.size(),
        )?;
    }
    if let Some(&at) = p.params.get(5) {
        for (i, &out) in bufs.outputs[p.reads.len()..].iter().enumerate() {
            dev.l
                .copy(out, maps + (at as usize + 128 * b * i) as u64, 128 * b)?;
        }
    }
    Ok(())
}

/// One gather of `[b, c, nx, ny, nz]` at `src` through the per-item axis maps (and channel
/// maps when `cmap` is set) into `rc` channels of `[ox, oy, oz]` at `dst`; `sz`-byte elements.
pub(super) fn gather(
    (dev, name): (&Dev, &str),
    (src, dst): (u64, u64),
    (maps, cmap, fill): (u64, u64, u64),
    [b, c, nx, ny, nz, rc]: [usize; 6],
    [ox, oy, oz]: [usize; 3],
    sz: usize,
) -> Result<()> {
    let ovox = ox * oy * oz;
    let rows = u32::try_from(b * rc).ok().filter(|&r| r < 65536);
    let blocks = u32::try_from(ovox.div_ceil(BLOCK as usize)).ok();
    let (Some(rows), Some(blocks)) = (rows, blocks) else {
        return Err(Error::Unsupported(format!(
            "{name}: {ovox} voxels by {} rows exceed one gather launch",
            b * rc
        )));
    };
    let mut a = [
        Arg::P(src),
        Arg::P(dst),
        Arg::P(maps),
        Arg::P(cmap),
        Arg::P(fill),
        u(c),
        u(nx),
        u(ny),
        u(nz),
        u(rc),
        u(ox),
        u(oy),
        u(oz),
    ];
    let xrows = u32::try_from(b * rc * ox).ok().filter(|&r| r < 65536);
    let xblocks = u32::try_from((oy * oz).div_ceil(BLOCK as usize)).ok();
    if let (Some(xr), Some(xb)) = (xrows, xblocks) {
        dev.l
            .run(&format!("cp_gather_x{sz}"), (xb.max(1), xr), BLOCK, &mut a)?;
    } else {
        dev.l.run(
            &format!("cp_gather{sz}"),
            (blocks.max(1), rows),
            BLOCK,
            &mut a,
        )?;
    }
    Ok(())
}

/// Each item's maximum/minimum element into its fill slot (`st`: 24 bytes per item).
fn extreme(
    dev: &Dev,
    (x, per, b): (u64, usize, usize),
    (dt, stat): (DType, u32),
    st: u64,
    fill: u64,
) -> Result<()> {
    let tag = stat_tag(dt).ok_or_else(|| Error::Unsupported(format!("{dt:?} statistic fill")))?;
    let mut a = [Arg::P(st), u(b), Arg::U(stat)];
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
        u(b),
        Arg::P(fill),
    ];
    dev.run(&format!("cp_xf_{tag}"), b, &mut a)
}
