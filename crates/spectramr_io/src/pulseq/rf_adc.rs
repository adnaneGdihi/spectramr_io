//! What the players take from RF pulses and ADC events, and what they refuse of them.

use super::events::Rf;
use super::lines::bad;
use super::parse::Sequence;
use super::played::ps;
use super::{GAMMA_HZ_PER_T, Offset};
use crate::core::error::Result;

pub(super) fn phase(o: Offset, field_t: f64) -> f64 {
    o.rad + o.phase_ppm * 1e-6 * GAMMA_HZ_PER_T * field_t
}

fn no_frequency(o: Offset, line: usize, what: &str) -> Result<()> {
    if o.hz != 0.0 || o.freq_ppm != 0.0 {
        return Err(bad(
            line,
            format!("{what} has a frequency offset, which the sequence engine does not model"),
        ));
    }
    Ok(())
}

/// The samples of one ADC event, in picoseconds.
pub(super) struct Sampled {
    pub times: Vec<i64>,
    pub dwell_s: f64,
    pub phase_rad: f64,
    line: usize,
}

impl Sampled {
    /// Refuses an event that lasts to the RF centre at `end`.
    pub fn within(&self, end: i64) -> Result<()> {
        if self.times[self.times.len() - 1] >= end {
            return Err(bad(self.line, "an ADC straddles an RF pulse"));
        }
        Ok(())
    }

    pub fn middle(&self) -> i64 {
        self.times[self.times.len() / 2]
    }
}

/// Refuses an ADC event before the first RF centre of `at`.
pub(super) fn first_adc(adcs: &[Sampled], at: &[i64]) -> Result<()> {
    match adcs.first() {
        Some(a) if at.first().is_none_or(|&t| a.times[0] <= t) => {
            Err(bad(a.line, "an ADC precedes the first RF pulse"))
        }
        _ => Ok(()),
    }
}

/// Refuses a pulse that one rotation cannot stand for.
pub(super) fn one_rotation(s: &Sequence, r: &Rf) -> Result<()> {
    no_frequency(r.offset, r.line, "the RF pulse")?;
    if r.phase != 0
        && s.shapes[&r.phase].iter().any(|v| {
            let turn = (v * 2.0).rem_euclid(1.0);
            turn.min(1.0 - turn) > 1e-3
        })
    {
        return Err(bad(
            r.line,
            "an RF phase that turns during the pulse (adiabatic or multiband) is not modelled",
        ));
    }
    Ok(())
}

pub(super) fn sampled(s: &Sequence, start: &[i64], field_t: f64) -> Result<Vec<Sampled>> {
    let mut out = Vec::new();
    for (i, b) in s.blocks.iter().enumerate().filter(|(_, b)| b.adc != 0) {
        let a = &s.adc[&b.adc];
        no_frequency(a.offset, a.line, "the ADC")?;
        if a.phase_shape != 0 {
            return Err(bad(a.line, "an ADC phase shape is not modelled"));
        }
        out.push(Sampled {
            times: (0..a.n)
                .map(|n| start[i] + ps(a.delay_s + a.dwell_s * (n as f64 + 0.5)))
                .collect(),
            dwell_s: a.dwell_s,
            phase_rad: phase(a.offset, field_t),
            line: b.line,
        });
    }
    Ok(out)
}
