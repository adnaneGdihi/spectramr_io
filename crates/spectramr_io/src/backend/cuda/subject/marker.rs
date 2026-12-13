//! The body of `SyntheticMarkerTransform` (`transforms::device::marker`): uniforms uploaded, the
//! per-item peaks, the planes, then the marker.

use super::{Buffers, Dev, SizeCtx, aligned};
use crate::backend::cuda::runtime::rt::Arg;
use crate::core::error::{Error, Result};
use crate::transforms::device::{Call, Plan, batch};

fn params(p: &Plan) -> Result<[f64; 8]> {
    p.params[..]
        .try_into()
        .map_err(|_| Error::Value("malformed SyntheticMarker plan".into()))
}

/// `[uniforms, peaks, planes]` offsets and the total.
fn layout(p: &Plan, b: usize) -> Result<([usize; 3], usize)> {
    let v = params(p)?;
    let (h, w) = (v[5] as usize, v[6] as usize);
    let u = aligned(p.tables.len());
    let k = aligned(8 * b);
    Ok(([0, u, u + k], u + k + aligned(4 * b * h * w)))
}

pub(super) fn bytes(p: &Plan, call: &Call, _: &SizeCtx) -> Result<usize> {
    Ok(layout(p, batch(call)?)?.1)
}

pub(super) fn run(dev: &Dev, p: &Plan, call: &Call, bufs: &Buffers) -> Result<()> {
    let b = batch(call)?;
    let [markers, den, amp, code, per, h, w, d] = params(p)?;
    let ([u, peak, plane], _) = layout(p, b)?;
    dev.l.upload(dev.at(u), &p.tables)?;
    let (u, peak, plane) = (dev.at(u), dev.at(peak), dev.at(plane));
    let tag = ["f4", "f8", "c8", "c16"][code as usize];
    let bb = u32::try_from(b).map_err(|_| Error::Unsupported(format!("{b} items")))?;
    let mut a = [Arg::P(bufs.inputs[0]), Arg::P(peak), Arg::L(per as u64)];
    dev.l.run(&format!("mk_peak_{tag}"), (bb, 1), 256, &mut a)?;
    let hw = (h * w) as usize;
    let mut a = [
        Arg::P(u),
        Arg::P(plane),
        Arg::U(markers as u32),
        Arg::U(h as u32),
        Arg::U(w as u32),
        Arg::F(den as f32),
        Arg::U(bb),
    ];
    dev.run("mk_plane", hw * b, &mut a)?;
    let wide = code as usize % 2 == 1;
    let amp = if wide {
        Arg::D(amp)
    } else {
        Arg::F(amp as f32)
    };
    let mut a = [
        Arg::P(plane),
        Arg::P(peak),
        Arg::P(bufs.outputs[0]),
        amp,
        Arg::L(per as u64),
        Arg::L(hw as u64),
        Arg::U(d as u32),
        Arg::U(bb),
    ];
    dev.run(
        if wide { "mk_out_d" } else { "mk_out_f" },
        per as usize * b,
        &mut a,
    )
}
