//! The physiological (PMU) signals of a TWIX measurement: the ECG leads, pulse and respiratory
//! waveforms and the ECG trigger marks, on the clock of the readouts.
//!
//! They are stored in sync lines named `PMUData`. After the 192-byte scan header (VD/VE):
//!
//! | bytes | field |
//! |---|---|
//! | 0..4 | packet size `n` (u32) |
//! | 4..56 | name, NUL-padded |
//! | 56..60 | swapped (u32), 0 |
//! | 60..60+n | the packet; what follows is padding |
//!
//! The packet, u32 words: an unnamed word (twixtools `timestamp0`, 0 in every file seen), the time
//! of its first sample in ticks, its number, its duration in 0.1 ms. Then per channel a magic
//! (`0x0101_0000` ECG1 ... `0x0108_0000` EXT2), the sample period in 0.1 ms, and
//! `duration / period` (floor) pairs of u16: value, mark. `0x01FF_0000` ends the packet at byte
//! `n`. A channel is left out only of a packet shorter than its period; any other absence raises.
//!
//! Clock: 2.5 ms ticks since midnight, as `line_timestamp`. Sample `i` is at
//! `time + i x period / 25` ticks. Checked on the free-running scans of Zenodo 13868462
//! (syngo MR XA20): the packet's time equals its scan header's TimeStamp, packets of 1000 units are 40 (once
//! per scan 39) ticks apart, and the last packet's time plus duration is the last readout's time
//! within a tick. A 39-tick step makes two samples share one time; times are returned as stored.
//! They restart at midnight (34,560,000 ticks); the samples of a packet that spans it run past that
//! number, and the next packet starts near 0.
//! The layout is that of twixtools `PMUblock`, which twixtools itself applies to VD/VE only.
//!
//! Anything else raises. The layout is told by its magics, not by the software version: twixtools
//! also knows two newer ones of syngo XA (`PMUblockVA`, `PMUblockVA61`), whose magics differ.
//! VB files are refused: no real one was available, and no source says where their sync data
//! starts (twixtools reads it from the first byte of the MDH). Sync lines with another name
//! (pilot tone, adjustments, `PMULearnPhase`) are counted by name and not decoded.
//!
//! Marks are one event word for all channels, sampled at each channel's period: a coarser channel
//! misses events, so a mark in `PULS` or `RESP` is an ECG trigger that fell on its grid, not a
//! pulse or a breath. Triggers are therefore taken from the ECG leads, which must agree. A mark
//! held over consecutive samples is one trigger, at its first sample.

use super::dtype::DType;
use super::error::{Error, Result};
use super::le::{u16_at, u32_at};
use super::reader::{Attr, Attrs};
use super::staged;
use super::twix::{array, format_name, measurement_index};
use super::twix_mdh::Format;
use super::twix_meas::{locate, pread, read_header};
use super::twix_walk::{SyncLine, walk};
use std::collections::BTreeMap;
use std::fs::File;
use std::path::Path;

const NAMES: [&str; 8] = [
    "ECG1", "ECG2", "ECG3", "ECG4", "PULS", "RESP", "EXT1", "EXT2",
];
const LEADS: usize = 4;
const END: u32 = 0x01FF_0000;
/// The mark of an ECG trigger. `0x2000` also occurs, rarely and between two triggers; its meaning
/// is not documented, so it is left in `mark` and is no trigger.
const TRIGGER: u16 = 0x4000;
/// Packet time units (0.1 ms) per 2.5 ms tick.
const UNITS_PER_TICK: u32 = 25;
const SEQ_HEADER: u64 = 60;

/// One channel, joined over the packets.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Channel {
    /// Sample period in 0.1 ms.
    pub period: u32,
    pub time: Vec<f64>,
    pub value: Vec<u16>,
    pub mark: Vec<u16>,
}

#[derive(Clone, Copy, Debug)]
pub struct Packet {
    pub time: u32,
    /// In 0.1 ms.
    pub duration: u32,
    /// The channels it holds, by `NAMES`.
    pub holds: [bool; 8],
}

#[derive(Debug, Default)]
pub struct Pmu {
    /// By `NAMES`; `None` for a channel no packet holds.
    pub channels: [Option<Channel>; 8],
    pub packets: Vec<Packet>,
}

fn layout(what: impl std::fmt::Display) -> Error {
    Error::Unsupported(format!(
        "PMU packet layout is not the known one (magics 0x0101_0000 to 0x0108_0000): {what}"
    ))
}

impl Pmu {
    /// Appends packet `p` (the bytes after the 60-byte header), sent at scan-header time `sent`.
    pub fn push(&mut self, p: &[u8], sent: u32) -> Result<()> {
        if p.len() < 20 || !p.len().is_multiple_of(4) {
            return Err(layout(format_args!("{} bytes", p.len())));
        }
        let (time, duration) = (u32_at(p, 4), u32_at(p, 12));
        if time != sent {
            return Err(layout(format_args!(
                "its time {time} is not its scan header's TimeStamp {sent}"
            )));
        }
        let (mut at, mut seen) = (16, [false; 8]);
        while u32_at(p, at) != END {
            let magic = u32_at(p, at);
            let c = (0..8)
                .find(|&c| magic == 0x0101_0000 + ((c as u32) << 16))
                .ok_or_else(|| layout(format_args!("channel magic {magic:#010x} at byte {at}")))?;
            if std::mem::replace(&mut seen[c], true) {
                return Err(layout(format_args!("{} occurs twice", NAMES[c])));
            }
            let period = u32_at(p, at + 4);
            let n = duration.checked_div(period).unwrap_or(0) as usize;
            // The 4 bytes after the samples are the next magic or the end.
            let pairs = n
                .checked_mul(4)
                .and_then(|b| p.get(at + 8..(at + 8).checked_add(b)?))
                .filter(|b| n > 0 && at + 12 + b.len() <= p.len())
                .ok_or_else(|| {
                    layout(format_args!(
                        "{} has period {period} in a packet of duration {duration} and {} bytes",
                        NAMES[c],
                        p.len()
                    ))
                })?;
            let ch = self.channels[c].get_or_insert_with(|| Channel {
                period,
                ..Channel::default()
            });
            if ch.period != period {
                return Err(layout(format_args!(
                    "{} changes its period from {} to {period}",
                    NAMES[c], ch.period
                )));
            }
            for (i, pair) in pairs.as_chunks::<4>().0.iter().enumerate() {
                let units = i as f64 * f64::from(period);
                ch.time
                    .push(f64::from(time) + units / f64::from(UNITS_PER_TICK));
                ch.value.push(u16_at(pair, 0));
                ch.mark.push(u16_at(pair, 2));
            }
            at += 8 + pairs.len();
        }
        if at + 4 != p.len() {
            return Err(layout(format_args!(
                "it ends at byte {} of {}",
                at + 4,
                p.len()
            )));
        }
        self.packets.push(Packet {
            time,
            duration,
            holds: seen,
        });
        Ok(())
    }

    /// Raises when a packet lacks a channel of the measurement that it is long enough to sample.
    pub fn check_channels(&self) -> Result<()> {
        for (c, ch) in self.channels.iter().enumerate() {
            let Some(period) = ch.as_ref().map(|ch| ch.period) else {
                continue;
            };
            if let Some(p) = (self.packets.iter()).find(|p| !p.holds[c] && p.duration >= period) {
                return Err(layout(format_args!(
                    "the packet at {} of duration {} lacks {}, which others hold",
                    p.time, p.duration, NAMES[c]
                )));
            }
        }
        Ok(())
    }

    /// The times of the ECG triggers; `None` without an ECG lead.
    pub fn triggers(&self) -> Result<Option<Vec<f64>>> {
        let mut leads = self.channels[..LEADS].iter().flatten();
        let Some(first) = leads.next() else {
            return Ok(None);
        };
        if leads.any(|l| l.mark != first.mark || l.time != first.time) {
            return Err(layout("the ECG leads carry different marks"));
        }
        // Packets start on whole ticks, so consecutive samples are up to a tick over a period apart.
        let step = f64::from(first.period) / f64::from(UNITS_PER_TICK) + 1.0;
        let (mut out, mut held) = (Vec::new(), None::<f64>);
        for (&t, &m) in first.time.iter().zip(&first.mark) {
            let on = m & TRIGGER != 0;
            if on && held.is_none_or(|before| t - before > step) {
                out.push(t);
            }
            held = on.then_some(t);
        }
        Ok(Some(out))
    }
}

/// The name of a sync line, and its packet when it is `PMUData`.
fn packet(file: &File, s: &SyncLine) -> Result<(String, Option<Vec<u8>>)> {
    let lead = Format::Vd.head_len();
    let (at, room) = (s.off + lead, s.len - lead);
    if room < SEQ_HEADER {
        return Err(layout(format_args!(
            "the sync line at byte {} has {room} bytes after its scan header",
            s.off
        )));
    }
    let mut head = [0u8; SEQ_HEADER as usize];
    pread(file, at, &mut head)?;
    let name = head[4..56].split(|&b| b == 0).next().unwrap_or_default();
    let name = String::from_utf8_lossy(name).into_owned();
    if name != "PMUData" {
        return Ok((name, None));
    }
    let (size, swapped) = (u64::from(u32_at(&head, 0)), u32_at(&head, 56));
    if swapped != 0 || size > room - SEQ_HEADER {
        return Err(layout(format_args!(
            "{size} bytes in a sync line with room for {}, swapped {swapped}",
            room - SEQ_HEADER
        )));
    }
    let mut body = vec![0u8; size as usize];
    pread(file, at + SEQ_HEADER, &mut body)?;
    Ok((name, Some(body)))
}

/// The signals of the measurement `key` names, as the dict of `read_twix_pmu`.
pub fn read(path: &Path, key: Option<&str>) -> Result<Attrs> {
    let file = staged::open(path)?;
    let (is_vd, ms) = locate(&file, file.metadata()?.len())?;
    if !is_vd {
        return Err(Error::Unsupported(
            "the PMU signals of a VB TWIX file are not read: their layout is not verified".into(),
        ));
    }
    let (index, m) = measurement_index(key, &ms)?;
    let scan = walk(&file, Format::Vd, m, read_header(&file, m)?.len() as u64)?;
    let (mut pmu, mut others) = (Pmu::default(), BTreeMap::<String, i64>::new());
    for s in &scan.syncs {
        match packet(&file, s)? {
            (_, Some(body)) => pmu.push(&body, s.timestamp)?,
            (name, None) => *others.entry(name).or_default() += 1,
        }
    }
    if pmu.packets.is_empty() {
        return Err(Error::Value(format!(
            "TWIX measurement {index} holds no PMUData packet (its other sync lines: {others:?})"
        )));
    }
    pmu.check_channels()?;
    let trigger = pmu.triggers()?.map_or(Attr::None, |t| times(&t));
    let channels = NAMES.iter().zip(&pmu.channels);
    let signals = channels.filter_map(|(n, c)| Some((n.to_string(), signal(c.as_ref()?))));
    let starts: Vec<u32> = pmu.packets.iter().map(|p| p.time).collect();
    let durations: Vec<f64> = (pmu.packets.iter())
        .map(|p| f64::from(p.duration) / 10.0)
        .collect();
    let lines: Vec<u32> = scan.lines.iter().map(|l| l.head.timestamp).collect();
    Ok(vec![
        ("format".into(), Attr::Str(format_name(Format::Vd).into())),
        ("measurement".into(), Attr::Int(index as i64)),
        ("n_measurements".into(), Attr::Int(ms.len() as i64)),
        ("tick_ms".into(), Attr::Float(2.5)),
        ("trigger_timestamp".into(), trigger),
        ("signals".into(), Attr::Dict(signals.collect())),
        ("packet_timestamp".into(), stamps(&starts)),
        ("packet_duration_ms".into(), times(&durations)),
        ("line_timestamp".into(), stamps(&lines)),
        (
            "other_sync_lines".into(),
            Attr::Dict(others.into_iter().map(|(k, n)| (k, Attr::Int(n))).collect()),
        ),
    ])
}

fn signal(c: &Channel) -> Attr {
    let words = |v: &[u16]| {
        let bytes = v.iter().flat_map(|x| x.to_ne_bytes()).collect();
        array(DType::U16, &[v.len()], bytes)
    };
    Attr::Dict(vec![
        ("period_ms".into(), Attr::Float(f64::from(c.period) / 10.0)),
        ("timestamp".into(), times(&c.time)),
        ("value".into(), words(&c.value)),
        ("mark".into(), words(&c.mark)),
    ])
}

fn times(v: &[f64]) -> Attr {
    let bytes = v.iter().flat_map(|x| x.to_ne_bytes()).collect();
    array(DType::F64, &[v.len()], bytes)
}

fn stamps(v: &[u32]) -> Attr {
    let bytes = v.iter().flat_map(|x| x.to_ne_bytes()).collect();
    array(DType::U32, &[v.len()], bytes)
}
