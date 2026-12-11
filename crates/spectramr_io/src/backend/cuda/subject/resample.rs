//! The body of `Resample` and `Resize` (`transforms::device::resample`): per resampled image, the
//! scanline ends (`rs_lines`) and the typed sample (`rs_sample_<pixel>`) of the transforms
//! module, then the host-computed output affines copied over `<key>.affine`. A `Resize` fix-up
//! (`params` past `7n`) resamples into a workspace copy and gathers it to the target shape with
//! `CropOrPad`'s gather. Workspace: the plan's tables, 48 bytes per output scanline of the
//! widest image, then for a fix-up the largest resampled copy.

use super::crop_pad::gather;
use super::{Buffers, Dev, SizeCtx, aligned};
use crate::backend::cuda::runtime::rt::Launch;
use crate::backend::cuda::transforms::{lanec, rs_pass};
use crate::core::error::{Error, Result};
use crate::transforms::device::resample::pixel_tag;
use crate::transforms::device::{Call, Plan, batch, image5, input};

const PARAMS: usize = 7;

fn per_image(p: &Plan) -> std::slice::Chunks<'_, f64> {
    p.params[..PARAMS * p.reads.len()].chunks(PARAMS)
}

fn lines(p: &Plan, b: usize) -> usize {
    let most = per_image(p).map(|q| q[6] as usize).max();
    48 * b * most.unwrap_or(0)
}

/// The fix-up's `[maps, fill, x, y, z]`, when the plan has one.
fn fix_up(p: &Plan) -> Option<[usize; 5]> {
    let q = p.params.get(PARAMS * p.reads.len()..)?;
    (q.len() == 5).then(|| [0, 1, 2, 3, 4].map(|i| q[i] as usize))
}

/// The largest resampled copy a fix-up stages, in bytes.
fn copy_bytes(p: &Plan, call: &Call) -> Result<usize> {
    if fix_up(p).is_none() {
        return Ok(0);
    }
    let mut most = 0;
    for (key, q) in p.reads.iter().zip(per_image(p)) {
        let t = input(call, key)?;
        let [b, c, ..] = image5(call.name, key, t)?;
        most = most.max(b * c * q[3] as usize * q[4] as usize * q[5] as usize * t.dtype.size());
    }
    Ok(most)
}

pub(super) fn bytes(p: &Plan, call: &Call, _: &SizeCtx) -> Result<usize> {
    let ws = aligned(p.tables.len()) + aligned(lines(p, batch(call)?));
    Ok(ws + aligned(copy_bytes(p, call)?))
}

pub(super) fn run(dev: &Dev, p: &Plan, call: &Call, bufs: &Buffers) -> Result<()> {
    let b = batch(call)?;
    let tab = dev.at(0);
    dev.l.upload(tab, &p.tables)?;
    let ln = dev.at(aligned(p.tables.len()));
    let copy = dev.at(aligned(p.tables.len()) + aligned(lines(p, b)));
    let c0 = Launch::new(&lanec::MODULE, dev.ordinal, dev.l.stream())?;
    for (j, (key, q)) in p.reads.iter().zip(per_image(p)).enumerate() {
        let t = input(call, key)?;
        let c = image5(call.name, key, t)?[1];
        let [rows, aff, linear, ox, oy, oz, plane] = [0, 1, 2, 3, 4, 5, 6].map(|i| q[i] as usize);
        let kernel = pixel_tag(t.dtype)?;
        let fix = fix_up(p);
        let io = (
            bufs.inputs[j],
            if fix.is_some() {
                copy
            } else {
                bufs.outputs[2 * j]
            },
        );
        let g = (tab + rows as u64, ln);
        rs_pass(
            (&c0, kernel),
            io,
            g,
            [b, c, plane, ox * oy * oz],
            linear != 0,
        )?;
        if let Some([maps, fill, sx, sy, sz]) = fix {
            let (m, f) = (tab + maps as u64, tab + fill as u64);
            let d = [b, c, ox, oy, oz, c];
            let o = (copy, bufs.outputs[2 * j]);
            gather(
                (dev, call.name),
                o,
                (m, 0, f),
                d,
                [sx, sy, sz],
                t.dtype.size(),
            )?;
        }
        let out = *bufs
            .outputs
            .get(2 * j + 1)
            .ok_or_else(|| Error::Value(format!("{}: no affine output for {key}", call.name)))?;
        dev.l.copy(out, tab + aff as u64, 128 * b)?;
    }
    Ok(())
}
