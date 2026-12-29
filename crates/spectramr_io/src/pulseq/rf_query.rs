//! The RF pulses of a sequence as sampled waveforms with the z gradient played under them, for a
//! computation of the slice profile.

use super::events::RfUse;
use super::lines::bad;
use super::parse::Sequence;
use super::played::{Pulse, events, ps, sec};
use super::rf_adc::{file_phase, frequency};
use crate::core::error::Result;
use std::collections::HashMap;
use std::f64::consts::TAU;

/// Samples of a pulse whose shape has its own times.
const MAX_SAMPLES: usize = 4096;

#[derive(Clone, Debug)]
pub struct PulseShape {
    pub flip_deg: f64,
    pub excitation: bool,
    pub refocusing: bool,
    /// Sample times from the effective rotation, seconds.
    pub t_s: Vec<f64>,
    /// Seconds each sample stands for.
    pub dt_s: Vec<f64>,
    /// B1 in Hz.
    pub re: Vec<f64>,
    pub im: Vec<f64>,
    /// Mean z gradient (Hz/m) under the pulse, and its largest departure from the mean.
    pub gz: f64,
    pub gz_spread: f64,
    /// `[gx, gy, gz]` (Hz/m) at every sample.
    pub grad: Vec<[f64; 3]>,
    /// Frequency offset of the pulse at `field_t`, Hz; not in `re` and `im`.
    pub offset_hz: f64,
    /// Phase offset of the event at `field_t`, radians, with the sign of the file, that of `offset_hz`; not in
    /// `re` and `im`. The players count its negative (`rf_adc::phase`).
    pub phase_rad: f64,
}

/// One played RF pulse as the file states it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PulseEvent {
    /// Centre from the start of the sequence, seconds.
    pub center_s: f64,
    /// Use letter of the file, `u` when it states none.
    pub letter: char,
    /// Id of its RF event, and the index of its block.
    pub event: u64,
    pub block: usize,
    /// Which of the different sample sets it plays, counted in the order of play.
    pub wave: usize,
}

/// Every RF pulse of `s` in play order.
pub fn pulse_events(s: &Sequence) -> Result<Vec<PulseEvent>> {
    let e = events(s)?;
    let mut waves = HashMap::new();
    Ok(e.pulses
        .iter()
        .map(|p| {
            let event = s.blocks[p.block].rf;
            let r = &s.rf[&event];
            let next = waves.len();
            PulseEvent {
                center_s: sec(e.start[p.block] + p.center),
                letter: r.letter,
                event,
                block: p.block,
                wave: *waves
                    .entry((r.amp_hz.to_bits(), r.mag, r.phase, r.time))
                    .or_insert(next),
            }
        })
        .collect())
}

/// The frequency offset in Hz of every ADC event of `s` in play order.
pub fn adc_frequencies(s: &Sequence, field_t: f64) -> Vec<f64> {
    let on = s.blocks.iter().filter(|b| b.adc != 0);
    on.map(|b| frequency(s.adc[&b.adc].offset, field_t))
        .collect()
}

/// Whether each RF pulse excites and whether it refocuses, in play order: [`pulses`] without the
/// waveforms.
pub fn roles(s: &Sequence) -> Result<Vec<(bool, bool)>> {
    let role = |p: &Pulse| (p.use_ == RfUse::Excitation, p.use_ == RfUse::Refocusing);
    Ok(events(s)?.pulses.iter().map(role).collect())
}

/// `field_t` scales the ppm part of the offsets. `distinct` keeps the first pulse of each
/// [`PulseEvent::wave`] alone.
pub fn pulses(s: &Sequence, field_t: f64, distinct: bool) -> Result<Vec<PulseShape>> {
    let e = events(s)?;
    let waves = if distinct {
        pulse_events(s)?
    } else {
        Vec::new()
    };
    let mut out = Vec::new();
    for (i, p) in e.pulses.iter().enumerate() {
        if waves.get(i).is_some_and(|w| w.wave != out.len()) {
            continue;
        }
        let r = &s.rf[&s.blocks[p.block].rf];
        let mag = &s.shapes[&r.mag];
        let n = mag.len();
        let t: Vec<f64> = match r.time {
            0 => (0..n).map(|i| (i as f64 + 0.5) * s.rf_raster).collect(),
            id => s.shapes[&id].iter().map(|v| v * s.rf_raster).collect(),
        };
        let phase = (r.phase != 0).then(|| &s.shapes[&r.phase]);
        let angle = |i: usize| TAU * phase.map_or(0.0, |v| v[i]);
        let value = |i: usize| {
            let (sin, cos) = angle(i).sin_cos();
            (r.amp_hz * mag[i] * cos, r.amp_hz * mag[i] * sin)
        };
        // A shape with its own times is piecewise linear between them: sample it evenly.
        let (t, dt, values): (Vec<f64>, Vec<f64>, Vec<(f64, f64)>) = if r.time == 0 {
            (t, vec![s.rf_raster; n], (0..n).map(value).collect())
        } else {
            let span = t[n - 1] - t[0];
            let m = ((span / s.rf_raster).round() as usize).clamp(1, MAX_SAMPLES);
            let step = span / m as f64;
            let at: Vec<f64> = (0..m).map(|j| t[0] + (j as f64 + 0.5) * step).collect();
            let values = at
                .iter()
                .map(|&x| {
                    let i = t.partition_point(|&v| v < x).clamp(1, n - 1);
                    let w = (x - t[i - 1]) / (t[i] - t[i - 1]);
                    let (a, b) = (value(i - 1), value(i));
                    (a.0 + w * (b.0 - a.0), a.1 + w * (b.1 - a.1))
                })
                .collect();
            (at, vec![step; m], values)
        };
        let (re, im): (Vec<f64>, Vec<f64>) = values.into_iter().unzip();
        let center = p.center as f64 * 1e-12 - r.delay_s;
        let under = |axis: usize, t: &f64| {
            let at = ps(r.delay_s + t);
            e.grads[p.block][axis]
                .iter()
                .find(|q| ps(q.t0) <= at && at <= ps(q.t1) && q.t1 > q.t0)
                .map_or(0.0, |q| {
                    q.g0 + (q.g1 - q.g0) * ((at - ps(q.t0)) as f64 / ps(q.t1 - q.t0) as f64)
                })
        };
        let gz: Vec<f64> = t.iter().map(|t| under(2, t)).collect();
        let grad = t
            .iter()
            .zip(&gz)
            .map(|(t, z)| [under(0, t), under(1, t), *z])
            .collect();
        let total: f64 = dt.iter().sum();
        if total.is_nan() || total <= 0.0 {
            return Err(bad(r.line, "an RF pulse of no duration has no profile"));
        }
        let mean = gz.iter().zip(&dt).map(|(g, d)| g * d).sum::<f64>() / total;
        out.push(PulseShape {
            flip_deg: p.flip_deg,
            excitation: p.use_ == RfUse::Excitation,
            refocusing: p.use_ == RfUse::Refocusing,
            t_s: t.iter().map(|t| t - center).collect(),
            dt_s: dt,
            re,
            im,
            gz: mean,
            gz_spread: gz.iter().fold(0.0, |m, g| m.max((g - mean).abs())),
            grad,
            offset_hz: frequency(r.offset, field_t),
            phase_rad: file_phase(r.offset, field_t),
        });
    }
    Ok(out)
}
