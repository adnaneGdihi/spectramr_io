//! The event tables: blocks, RF, gradients (trapezoid and sampled) and ADC, per file version.

use super::lines::Line;
use crate::core::error::Result;
use std::collections::HashMap;

#[derive(Clone, Copy, Debug)]
pub struct Block {
    pub id: u64,
    pub units: u64,
    pub rf: u64,
    pub grad: [u64; 3],
    pub adc: u64,
    pub ext: u64,
    pub line: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RfUse {
    Excitation,
    Refocusing,
    Other,
    Undefined,
}

#[derive(Clone, Debug)]
pub struct Rf {
    pub amp_hz: f64,
    pub mag: u64,
    pub phase: u64,
    pub time: u64,
    /// Seconds from the shape start to the effective rotation; `None` in 1.4 files.
    pub center_s: Option<f64>,
    pub delay_s: f64,
    pub offset: Offset,
    pub use_: RfUse,
    /// The letter the file gives, `u` in 1.4 files, which state none.
    pub letter: char,
    pub line: usize,
}

#[derive(Clone, Copy, Debug)]
pub enum Grad {
    Trap {
        amp: f64,
        rise: f64,
        flat: f64,
        fall: f64,
        delay: f64,
        line: usize,
    },
    Arb {
        amp: f64,
        ends: Option<(f64, f64)>,
        shape: u64,
        time: i64,
        delay: f64,
        line: usize,
    },
}

/// Frequency and phase offsets of an RF or ADC event; the `ppm` parts scale with the field.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Offset {
    pub hz: f64,
    pub rad: f64,
    pub freq_ppm: f64,
    /// Radians per MHz of Larmor frequency.
    pub phase_ppm: f64,
}

#[derive(Clone, Copy, Debug)]
pub struct Adc {
    pub n: usize,
    pub dwell_s: f64,
    pub delay_s: f64,
    pub offset: Offset,
    /// Shape of a per-sample phase, 0 for none.
    pub phase_shape: u64,
    pub line: usize,
}

fn insert<T>(map: &mut HashMap<u64, T>, line: &Line<'_>, id: u64, v: T) -> Result<()> {
    if id == 0 || map.insert(id, v).is_some() {
        return Err(line.err(format!("event id {id} is zero or defined twice")));
    }
    Ok(())
}

pub(super) fn blocks(lines: &[Line<'_>]) -> Result<Vec<Block>> {
    let mut out: Vec<Block> = Vec::with_capacity(lines.len());
    for l in lines {
        let f = l.exactly(8, "a block")?;
        let v: Vec<u64> = f.iter().map(|s| l.int(s)).collect::<Result<_>>()?;
        out.push(Block {
            id: v[0],
            units: v[1],
            rf: v[2],
            grad: [v[3], v[4], v[5]],
            adc: v[6],
            ext: v[7],
            line: l.no,
        });
    }
    Ok(out)
}

/// `freq_ppm phase_ppm freq phase`, the order of the 1.5 columns.
fn offset(l: &Line<'_>, f: &[&str]) -> Result<Offset> {
    Ok(Offset {
        freq_ppm: l.num(f[0])?,
        phase_ppm: l.num(f[1])?,
        hz: l.num(f[2])?,
        rad: l.num(f[3])?,
    })
}

pub(super) fn rf(lines: &[Line<'_>], v15: bool) -> Result<HashMap<u64, Rf>> {
    let mut out = HashMap::new();
    for l in lines {
        let f = l.exactly(if v15 { 12 } else { 8 }, "an RF event")?;
        let (center_s, delay, use_) = if v15 {
            let use_ = match f[11] {
                "e" => RfUse::Excitation,
                "r" => RfUse::Refocusing,
                "i" | "s" | "p" | "o" => RfUse::Other,
                "u" => RfUse::Undefined,
                other => return Err(l.err(format!("unknown RF use {other:?}"))),
            };
            (Some(l.num(f[5])? * 1e-6), l.num(f[6])?, use_)
        } else {
            (None, l.num(f[5])?, RfUse::Undefined)
        };
        let offset = if v15 {
            offset(l, &f[7..11])?
        } else {
            offset(l, &["0", "0", f[6], f[7]])?
        };
        let ev = Rf {
            amp_hz: l.num(f[1])?,
            mag: l.int(f[2])?,
            phase: l.int(f[3])?,
            time: l.int(f[4])?,
            center_s,
            delay_s: delay * 1e-6,
            offset,
            use_,
            letter: if v15 {
                f[11].chars().next().unwrap_or('u')
            } else {
                'u'
            },
            line: l.no,
        };
        insert(&mut out, l, l.int(f[0])?, ev)?;
    }
    Ok(out)
}

pub(super) fn traps(lines: &[Line<'_>], out: &mut HashMap<u64, Grad>) -> Result<()> {
    for l in lines {
        let f = l.exactly(6, "a trapezoid")?;
        let us = |s: &str| -> Result<f64> { Ok(l.num(s)? * 1e-6) };
        let g = Grad::Trap {
            amp: l.num(f[1])?,
            rise: us(f[2])?,
            flat: us(f[3])?,
            fall: us(f[4])?,
            delay: us(f[5])?,
            line: l.no,
        };
        insert(out, l, l.int(f[0])?, g)?;
    }
    Ok(())
}

pub(super) fn arbs(lines: &[Line<'_>], v15: bool, out: &mut HashMap<u64, Grad>) -> Result<()> {
    for l in lines {
        let f = l.exactly(if v15 { 7 } else { 5 }, "a sampled gradient")?;
        let at = if v15 { 4 } else { 2 };
        let ends = if v15 {
            Some((l.num(f[2])?, l.num(f[3])?))
        } else {
            None
        };
        let time = f[at + 1]
            .parse::<i64>()
            .ok()
            .filter(|t| *t >= -1)
            .ok_or_else(|| l.err(format!("time shape id {:?}", f[at + 1])))?;
        let g = Grad::Arb {
            amp: l.num(f[1])?,
            ends,
            shape: l.int(f[at])?,
            time,
            delay: l.num(f[at + 2])? * 1e-6,
            line: l.no,
        };
        insert(out, l, l.int(f[0])?, g)?;
    }
    Ok(())
}

pub(super) fn adc(lines: &[Line<'_>], v15: bool) -> Result<HashMap<u64, Adc>> {
    let mut out = HashMap::new();
    for l in lines {
        let f = l.exactly(if v15 { 9 } else { 6 }, "an ADC event")?;
        let n = l.int(f[1])?;
        let ev = Adc {
            n: usize::try_from(n)
                .ok()
                .filter(|n| (1..=1 << 20).contains(n))
                .ok_or_else(|| l.err(format!("ADC sample count {n} is out of range")))?,
            dwell_s: l.num(f[2])? * 1e-9,
            delay_s: l.num(f[3])? * 1e-6,
            offset: if v15 {
                offset(l, &f[4..8])?
            } else {
                offset(l, &["0", "0", f[4], f[5]])?
            },
            phase_shape: if v15 { l.int(f[8])? } else { 0 },
            line: l.no,
        };
        if ev.dwell_s <= 0.0 {
            return Err(l.err("ADC dwell must be positive"));
        }
        insert(&mut out, l, l.int(f[0])?, ev)?;
    }
    Ok(out)
}
