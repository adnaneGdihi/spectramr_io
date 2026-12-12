//! The bodies of the layout stages (`transforms::device::layout`).

use super::{Buffers, Dev, SizeCtx, crop_pad};
use crate::backend::cuda::runtime::rt::Arg;
use crate::core::error::{Error, Result};
use crate::transforms::device::{Call, Plan, batch, image5, input};

const BLOCK: u32 = 256;

pub(super) fn bytes(p: &Plan, call: &Call, ctx: &SizeCtx) -> Result<usize> {
    match call.name {
        "SelectMiddleSlice" | "_EnsureMinimumSpatialSize" => crop_pad::bytes(p, call, ctx),
        _ => Ok(super::aligned(p.tables.len())),
    }
}

pub(super) fn run(dev: &Dev, p: &Plan, call: &Call, bufs: &Buffers) -> Result<()> {
    match call.name {
        "SelectMiddleSlice" => crop_pad::run(dev, p, call, bufs),
        "_EnsureMinimumSpatialSize" => minimum(dev, p, call, bufs),
        "SlabToChannel" => slab(dev, p, call, bufs),
        "ComplexToRealTransform" => c2r(dev, p, call, bufs),
        _ => coords(dev, p, call, bufs),
    }
}

/// The pads by the gather; with params past the gather's four, the acquired extent (the last
/// read) shifted by the leading pads.
fn minimum(dev: &Dev, p: &Plan, call: &Call, bufs: &Buffers) -> Result<()> {
    if p.params.len() == 4 {
        return crop_pad::run(dev, p, call, bufs);
    }
    let n = p.reads.len() - 1;
    let mut g = p.clone();
    g.reads.truncate(n);
    g.outputs.truncate(n);
    g.params.truncate(4); // params[4] would read as CentredFit's channel count
    let sub = Buffers {
        inputs: &bufs.inputs[..n],
        outputs: &bufs.outputs[..n],
        status: 0,
        record: (0, 0, 0),
        workspace: bufs.workspace,
        extents: None,
    };
    crop_pad::run(dev, &g, call, &sub)?;
    let t = input(call, &p.reads[n])?;
    let (b, m) = (t.shape[0], t.shape[1]);
    let l = |i: usize| Arg::L(p.params[4 + i] as i64 as u64);
    let mut a = [
        Arg::P(bufs.inputs[n]),
        Arg::P(bufs.outputs[n]),
        Arg::U(m as u32),
        Arg::U(b as u32),
        l(0),
        l(1),
        l(2),
    ];
    dev.run("ly_extent", b * m, &mut a)
}

fn slab(dev: &Dev, p: &Plan, call: &Call, bufs: &Buffers) -> Result<()> {
    for (j, key) in p.reads.iter().enumerate() {
        let t = input(call, key)?;
        let [b, c, x, y, z] = image5(call.name, key, t)?;
        let fold = p.params[j] as usize;
        let (xy, z) = if fold == 1 {
            (x * y * z, 1)
        } else {
            (x * y, z)
        };
        let rows = u32::try_from(b * c * z).ok().filter(|&r| r < 65536);
        let (Some(rows), Ok(blocks)) = (rows, u32::try_from(xy.div_ceil(BLOCK as usize))) else {
            return Err(Error::Unsupported(format!(
                "{}: {key} exceeds one launch",
                call.name
            )));
        };
        let u = |v: usize| Arg::U(v as u32);
        let mut a = [
            Arg::P(bufs.inputs[j]),
            Arg::P(bufs.outputs[j]),
            u(c),
            u(xy),
            u(z),
        ];
        let name = format!("ly_slab{}", t.dtype.size());
        dev.l.run(&name, (blocks.max(1), rows), BLOCK, &mut a)?;
    }
    Ok(())
}

fn c2r(dev: &Dev, p: &Plan, call: &Call, bufs: &Buffers) -> Result<()> {
    for (j, key) in p.reads.iter().enumerate() {
        let n: usize = input(call, key)?.shape.iter().product();
        let mut a = [
            Arg::P(bufs.inputs[j]),
            Arg::P(bufs.outputs[j]),
            Arg::L(p.params[2 * j] as u64),
            Arg::L(n as u64),
            Arg::U(p.params[2 * j + 1] as u32),
        ];
        dev.run("ly_c2r", n, &mut a)?;
    }
    Ok(())
}

fn coords(dev: &Dev, p: &Plan, call: &Call, bufs: &Buffers) -> Result<()> {
    if p.outputs.is_empty() {
        return Ok(());
    }
    let b = batch(call)?;
    let [x, y, z] = [p.params[0], p.params[1], p.params[2]].map(|v| v as usize);
    let vals = dev.at(0);
    dev.l.upload(vals, &p.tables)?;
    let u = |v: usize| Arg::U(v as u32);
    let mut a = [
        Arg::P(vals),
        Arg::P(bufs.outputs[0]),
        u(x),
        u(y),
        u(z),
        u(b),
    ];
    dev.run("ly_coords", 3 * x * y * z * b, &mut a)
}
