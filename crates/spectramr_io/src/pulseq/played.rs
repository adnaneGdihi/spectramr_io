//! The blocks as played: RF pulses with their centres and flip angles, gradient pieces and the
//! block start times, all in integer picoseconds.

use super::events::{Rf, RfUse};
use super::lines::bad;
use super::parse::Sequence;
use super::walk::Segment;
use super::wave::{Piece, pieces};
use crate::core::error::Result;
use std::collections::BTreeMap;

pub(super) fn ps(t: f64) -> i64 {
    (t * 1e12).round() as i64
}

pub(super) fn sec(t: i64) -> f64 {
    t as f64 * 1e-12
}

pub(super) struct Pulse {
    pub block: usize,
    /// From the block start.
    pub center: i64,
    pub flip_deg: f64,
    /// Phase of the RF integral (amplitude sign and shape), without the event's offset, counted as
    /// [`super::rf_adc::phase`] does.
    pub phase_rad: f64,
    pub use_: RfUse,
}

/// Effective rotation time from the shape start, flip angle and phase of the RF integral, and the
/// pulse duration.
fn rf_shape(s: &Sequence, r: &Rf) -> [f64; 4] {
    let mag = &s.shapes[&r.mag];
    let n = mag.len();
    let t: Vec<f64> = match r.time {
        0 => (0..n).map(|i| (i as f64 + 0.5) * s.rf_raster).collect(),
        id => s.shapes[&id].iter().map(|v| v * s.rf_raster).collect(),
    };
    let phase = (r.phase != 0).then(|| &s.shapes[&r.phase]);
    let value = |i: usize| {
        let a = std::f64::consts::TAU * phase.map_or(0.0, |p| p[i]);
        (mag[i] * a.cos(), mag[i] * a.sin())
    };
    let (mut re, mut im) = (0.0, 0.0);
    let duration = if r.time == 0 {
        for i in 0..n {
            let (a, b) = value(i);
            re += a * s.rf_raster;
            im += b * s.rf_raster;
        }
        n as f64 * s.rf_raster
    } else {
        for i in 1..n {
            let (a, b) = value(i - 1);
            let (c, d) = value(i);
            re += 0.5 * (a + c) * (t[i] - t[i - 1]);
            im += 0.5 * (b + d) * (t[i] - t[i - 1]);
        }
        t[n - 1]
    };
    let center = r.center_s.unwrap_or_else(|| {
        let peak = mag.iter().fold(0.0f64, |m, v| m.max(v.abs()));
        let at: Vec<usize> = (0..n).filter(|&i| mag[i].abs() >= peak * 0.99999).collect();
        0.5 * (t[at[0]] + t[at[at.len() - 1]])
    });
    let phase = -(r.amp_hz * im).atan2(r.amp_hz * re);
    [
        center,
        360.0 * r.amp_hz.abs() * re.hypot(im),
        phase,
        duration,
    ]
}

pub(super) struct Events {
    pub start: Vec<i64>,
    /// Per block and axis, from the block start.
    pub grads: Vec<[Vec<Piece>; 3]>,
    pub pulses: Vec<Pulse>,
}

impl Events {
    /// Whether what is transverse after pulse `i` is gone at the next one.
    pub fn spoiled_after(&self, s: &Sequence, i: usize) -> bool {
        let next = self.pulses.get(i + 1);
        s.ideal_spoiling && next.is_some_and(|p| p.use_ == RfUse::Excitation)
    }
}

pub(super) fn events(s: &Sequence) -> Result<Events> {
    let unit = ps(s.block_raster);
    let mut units: i64 = 0;
    let mut out = Events {
        start: Vec::with_capacity(s.blocks.len() + 1),
        grads: Vec::with_capacity(s.blocks.len()),
        pulses: Vec::new(),
    };
    let mut prev = [0.0f64; 3];
    let mut shapes: BTreeMap<u64, [f64; 4]> = BTreeMap::new();
    for (i, b) in s.blocks.iter().enumerate() {
        out.start.push(units);
        let dur = i64::try_from(b.units)
            .ok()
            .and_then(|u| u.checked_mul(unit))
            .filter(|d| units.checked_add(*d).is_some())
            .ok_or_else(|| bad(b.line, "block duration overflows"))?;
        units += dur;
        let fits = |end: f64, what: &str| {
            if ps(end) <= dur + 1000 {
                Ok(())
            } else {
                Err(bad(
                    b.line,
                    format!("block {}: the {what} event is longer than the block", b.id),
                ))
            }
        };
        if b.rf != 0 {
            let r = &s.rf[&b.rf];
            let shape = *shapes.entry(b.rf).or_insert_with(|| rf_shape(s, r));
            let [center, flip_deg, phase_rad, len] = shape;
            fits(r.delay_s + len, "RF")?;
            let use_ = match r.use_ {
                RfUse::Undefined if flip_deg > 90.01 => RfUse::Refocusing,
                RfUse::Undefined => RfUse::Excitation,
                u => u,
            };
            out.pulses.push(Pulse {
                block: i,
                center: ps(r.delay_s + center),
                flip_deg,
                phase_rad,
                use_,
            });
        }
        let mut block: [Vec<Piece>; 3] = Default::default();
        for axis in 0..3 {
            let id = b.grad[axis];
            if id == 0 {
                prev[axis] = 0.0;
                continue;
            }
            let (p, end) = pieces(s, id, prev[axis])?;
            fits(p.last().map_or(0.0, |p| p.t1), "gradient")?;
            prev[axis] = end;
            block[axis] = p;
        }
        out.grads.push(block);
        if b.adc != 0 {
            let a = &s.adc[&b.adc];
            fits(a.delay_s + a.n as f64 * a.dwell_s, "ADC")?;
        }
    }
    out.start.push(units);
    Ok(out)
}

/// The pieces of one axis over `blocks`, shifted to `origin`.
pub(super) fn axis_pieces(
    e: &Events,
    blocks: std::ops::Range<usize>,
    origin: i64,
    axis: usize,
) -> Vec<Segment> {
    let mut out = Vec::new();
    for b in blocks {
        let at = e.start[b] - origin;
        for p in &e.grads[b][axis] {
            let (t0, t1) = (at + ps(p.t0), at + ps(p.t1));
            if t1 > t0 {
                out.push((t0, t1, p.g0, p.g1));
            }
        }
    }
    out
}
