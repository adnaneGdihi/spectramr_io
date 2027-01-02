//! D59 `offres_blur_noncartesian` on the device: the host kernel's time-segmented NUFFT
//! ([`crate::degrade::offres`]) with every `(segment, sample, coil)` grid of a chunk of segments
//! in one batched cuFFT transform ([`super::offres_blur`]). The options, the segment count, the hat
//! weights and the draw are the host's own functions; the golden-angle trajectory and its ramp DCF
//! are the host's and uploaded; the plan, the gain probe, the smooth field and its peak are built on
//! the device. A given `b0_map_hz` is scaled to unit peak on the host and uploaded, one plane per
//! (sample, map channel); a given trajectory and its times are uploaded as they are. A non-finite
//! pixel spreads through the grid DFT to its whole slice, as on the host. Extra workspace: the
//! blur's region, then the field's ([`Regions`]).

use super::offres_blur::{self, FieldPlanes, Sizes, live_segments};
use crate::backend::cuda::degrade::WsCtx;
use crate::backend::cuda::degrade::{Dev, Outcome};
use crate::backend::cuda::runtime::common::{aligned, u};
use crate::backend::cuda::runtime::rt::{Arg, Launch};
use crate::core::error::{Error, Result};
use crate::core::meta::Meta;
use crate::degrade::draws::Kind;
use crate::degrade::grid::unit_axis;
use crate::degrade::inputs::InputShapes;
use crate::degrade::offres::{OffresBlur, offres_segments, reserve_trajectory};
use crate::degrade::offres_blur::Blur;
use crate::degrade::offres_inputs::{counts, readout, unit_map};
use crate::degrade::op::{OpSpec, bind};
use crate::degrade::{Call, Ctx};

/// The blur's region, then byte offsets of the field's tables, each 256-byte aligned.
struct Regions {
    blur: Sizes,
    axes: usize,
    uni: usize,
    field: usize,
    peak: usize,
    bytes: usize,
}

/// The extra region of an offres call at θ != 0 (`None` at θ = 0: nothing runs).
fn regions(
    shape: [usize; 4],
    theta: f64,
    o: &OffresBlur,
    inputs: &InputShapes,
    ordinal: i32,
) -> Result<Option<Regions>> {
    let [b, c, h, w] = shape;
    let n = counts(o, shape, inputs)?;
    let (sps, repeat) = (n.table, n.samples / n.table);
    if theta == 0.0 {
        return Ok(None);
    }
    let (_, segs) = offres_segments(o.max_cycles, theta, sps, repeat)?;
    reserve_trajectory(sps, repeat)?;
    // Given times are values, not shapes: bound the segments they reach (at most 3 per sample).
    let live = if n.given {
        segs.min(sps.saturating_mul(3))
    } else {
        live_segments(
            &readout(o, &n, &crate::degrade::Inputs::default())?.times,
            segs,
        )
    };
    let blur = offres_blur::sizes(ordinal, [b * c, h, w], &n, live)?;
    let mut at = blur.bytes;
    let mut take = |bytes: usize| {
        let o = at;
        at += aligned(bytes);
        o
    };
    Ok(Some(Regions {
        axes: take(4 * (h + w)),
        uni: take(4 * 16 * b),
        field: take(4 * b * n.fields * h * w),
        peak: take(4 * b),
        bytes: at,
        blur,
    }))
}

pub(super) fn extra(call: &Call, opts: &[(String, Meta)], _: &Launch, ws: &WsCtx) -> Result<usize> {
    let o = bind(&OffresBlur::SPEC, opts, OffresBlur::read)?;
    // A refused call sizes nothing here; `run` raises it after the draw, in the host's order.
    // One the process cannot hold raises now, before the workspace is allocated.
    match regions(call.shape, call.theta, &o, ws.inputs, ws.ordinal) {
        Err(Error::Memory(m)) => Err(Error::Memory(m)),
        r => Ok(r.ok().flatten().map_or(0, |s| s.bytes)),
    }
}

pub(super) fn run(
    dev: &Dev,
    ctx: &Ctx,
    opts: &[(String, Meta)],
    io: (u64, u64),
) -> Result<Outcome> {
    let o = bind(&OffresBlur::SPEC, opts, OffresBlur::read)?;
    let [b, c, h, w] = dev.shape;
    let shapes = InputShapes::from(ctx.inputs);
    let n = counts(&o, dev.shape, &shapes)?;
    let read = readout(&o, &n, ctx.inputs)?;
    let map = unit_map(b, n.fields * h * w, ctx.inputs)?;
    let draw = match map {
        Some(_) => None,
        None => {
            let u = ctx.draw("rand", Kind::Uniform, b, 16)?;
            u.sample(0)?;
            Some(u)
        }
    };
    let Some(z) = regions(dev.shape, ctx.theta, &o, &shapes, dev.ordinal)? else {
        return Ok(Outcome::Identity);
    };
    if dev.lay.extra_bytes < z.bytes {
        return Err(Error::Value(format!(
            "offres workspace region of {} bytes, the call needs {}",
            dev.lay.extra_bytes, z.bytes
        )));
    }
    let at = |off: usize| dev.at(dev.lay.extra + off);
    let mut field = FieldPlanes {
        field: at(z.field),
        peak: 0,
        per_peak: 1,
        group: c,
        per: n.fields,
    };
    let l = &dev.l;
    if let Some(v) = &map {
        l.upload(field.field, v)?;
    } else if let Some(draw) = &draw {
        let mut uni = Vec::with_capacity(16 * b);
        for s in 0..b {
            uni.extend(draw.sample(s)?);
        }
        let mut axes = unit_axis(h);
        axes.extend(unit_axis(w));
        l.upload(at(z.axes), &axes)?;
        l.upload(at(z.uni), &uni)?;
        field.peak = at(z.peak);
        l.zero(field.peak, 4 * b)?;
        let mut a = [
            Arg::P(at(z.uni)),
            u(b),
            u(h),
            u(w),
            Arg::F(1.5),
            Arg::P(at(z.axes)),
            Arg::P(field.field),
            Arg::P(field.peak),
        ];
        dev.run("of_field", b * h * w, &mut a)?;
    }
    let blur = Blur::new(o.max_cycles, ctx.theta, n, read)?;
    offres_blur::run((l, dev.ordinal), &blur, &z.blur, at(0), &field, io)?;
    Ok(Outcome::Computed)
}
