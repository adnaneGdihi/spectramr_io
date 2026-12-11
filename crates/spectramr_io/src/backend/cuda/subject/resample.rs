//! The body of `Resample` and `Resize` (`transforms::device::resample`): per resampled image, the
//! scanline ends (`rs_lines`) and the typed sample (`rs_sample_<pixel>`) of the transforms
//! module, then the host-computed output affines copied over `<key>.affine`. Workspace: the
//! plan's tables, then 48 bytes per output scanline of the widest image.

use super::{Buffers, Dev, SizeCtx, aligned};
use crate::backend::cuda::runtime::rt::Launch;
use crate::backend::cuda::transforms::{lanec, rs_pass};
use crate::core::error::{Error, Result};
use crate::transforms::device::resample::pixel_tag;
use crate::transforms::device::{Call, Plan, batch, image5, input};

const PARAMS: usize = 7;

fn lines(p: &Plan, b: usize) -> usize {
    let most = p.params.chunks(PARAMS).map(|q| q[6] as usize).max();
    48 * b * most.unwrap_or(0)
}

pub(super) fn bytes(p: &Plan, call: &Call, _: &SizeCtx) -> Result<usize> {
    Ok(aligned(p.tables.len()) + aligned(lines(p, batch(call)?)))
}

pub(super) fn run(dev: &Dev, p: &Plan, call: &Call, bufs: &Buffers) -> Result<()> {
    let b = batch(call)?;
    let tab = dev.at(0);
    dev.l.upload(tab, &p.tables)?;
    let ln = dev.at(aligned(p.tables.len()));
    let c0 = Launch::new(&lanec::MODULE, dev.ordinal, dev.l.stream())?;
    for (j, (key, q)) in p.reads.iter().zip(p.params.chunks(PARAMS)).enumerate() {
        let t = input(call, key)?;
        let c = image5(call.name, key, t)?[1];
        let [rows, aff, linear, ox, oy, oz, plane] = [0, 1, 2, 3, 4, 5, 6].map(|i| q[i] as usize);
        let kernel = pixel_tag(t.dtype)?;
        let io = (bufs.inputs[j], bufs.outputs[2 * j]);
        let g = (tab + rows as u64, ln);
        rs_pass(
            (&c0, kernel),
            io,
            g,
            [b, c, plane, ox * oy * oz],
            linear != 0,
        )?;
        let out = *bufs
            .outputs
            .get(2 * j + 1)
            .ok_or_else(|| Error::Value(format!("{}: no affine output for {key}", call.name)))?;
        dev.l.copy(out, tab + aff as u64, 128 * b)?;
    }
    Ok(())
}
