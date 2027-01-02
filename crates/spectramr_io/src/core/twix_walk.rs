//! One pass over a measurement's line headers: the imaging lines are indexed (byte offset and
//! header fields), the sync lines too (byte range and time), every line is counted by class,
//! and the walk stops at ACQEND.
//!
//! Each step checks the line against the measurement end before reading it, with checked
//! arithmetic on every header-derived length, so a corrupt length raises instead of reading past
//! the measurement. A measurement that ends without an ACQEND line is truncated and raises, as
//! mapVBVD's `isEOF` path does for an incomplete file. A FlagsAndDMALength that disagrees with the
//! computed line size on an imaging line is refused (packed readouts, PackBit): the stride the
//! oracles use is only correct when the two agree.
//!
//! Peak memory: one `Imaging` record (about 60 bytes) per imaging line and 24 bytes per
//! sync line, plus one head buffer.
//! No sample is copied here, but the bytes ahead are hinted to the kernel: a header read costs a round
//! trip on NFS, and the sample pass wants the same bytes next. The walk is single-threaded, so it cannot depend on a thread count.

use super::advise::Window;
use super::error::{Error, Result};
use super::twix_mdh::{CLASS_NAMES, Class, Format, Head, classify, dma_len};
use super::twix_meas::{Measurement, pread};
use std::fs::File;

/// One imaging line: where it starts and what its header says.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Imaging {
    pub off: u64,
    pub head: Head,
}

/// One sync line: its byte range and TimeStamp.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SyncLine {
    pub off: u64,
    pub len: u64,
    pub timestamp: u32,
}

pub struct Scan {
    pub lines: Vec<Imaging>,
    pub syncs: Vec<SyncLine>,
    /// Line counts by `Class::index()`.
    pub counts: [u64; 8],
}

pub fn walk(file: &File, fmt: Format, m: Measurement, first_line: u64) -> Result<Scan> {
    let end = m.off + m.len;
    let mut pos = m.off.checked_add(first_line).ok_or_else(overflow)?;
    let (mut lines, mut syncs) = (Vec::new(), Vec::new());
    let mut counts = [0u64; 8];
    let mut head_buf = vec![0u8; fmt.head_len() as usize];
    let mut ahead = Window::new(file, pos, end);
    loop {
        if pos + fmt.head_len() > end {
            return Err(Error::Value(format!(
                "TWIX measurement ends at byte {end} before its ACQEND line (truncated file?)"
            )));
        }
        ahead.advance(pos);
        pread(file, pos, &mut head_buf)?;
        let head = fmt.parse_head(&head_buf);
        let class = classify(head.mask);
        counts[class.index()] += 1;
        if class == Class::AcqEnd {
            break;
        }
        let size = if class == Class::Sync {
            dma_len(head.dma)
        } else {
            fmt.line_bytes(head.samples, head.channels)
                .ok_or_else(overflow)?
        };
        if size < fmt.head_len() {
            return Err(Error::Value(format!(
                "{} line at byte {pos} has {size} bytes, under its {}-byte header",
                CLASS_NAMES[class.index()],
                fmt.head_len()
            )));
        }
        let next = pos.checked_add(size).ok_or_else(overflow)?;
        if next > end {
            return Err(Error::Value(format!(
                "{} line at byte {pos} of {size} bytes runs past the measurement end {end}",
                CLASS_NAMES[class.index()]
            )));
        }
        if class == Class::Sync {
            syncs.push(SyncLine {
                off: pos,
                len: size,
                timestamp: head.timestamp,
            });
        }
        if class == Class::Imaging {
            let computed = fmt
                .line_bytes(head.samples, head.channels)
                .ok_or_else(overflow)?;
            if dma_len(head.dma) != computed {
                return Err(Error::Unsupported(format!(
                    "packed readout at byte {pos}: FlagsAndDMALength is {} bytes, one ADC per \
                     channel is {computed} (PackBit / packed readouts are not read)",
                    dma_len(head.dma)
                )));
            }
            lines.push(Imaging { off: pos, head });
        }
        pos = next;
    }
    Ok(Scan {
        lines,
        syncs,
        counts,
    })
}

fn overflow() -> Error {
    Error::Value("TWIX line size overflows 64 bits (corrupt header)".into())
}

/// The one line shape every imaging line must share: `(samples, channels)`.
pub fn shape(lines: &[Imaging]) -> Result<(u16, u16)> {
    let first = lines
        .first()
        .ok_or_else(|| Error::Value("the measurement holds no imaging lines".into()))?
        .head;
    let shape = (first.samples, first.channels);
    for (i, l) in lines.iter().enumerate() {
        if (l.head.samples, l.head.channels) != shape {
            return Err(Error::Unsupported(format!(
                "ragged twix imaging lines: line {i} has {} channels x {} samples, line 0 has {} x {}",
                l.head.channels, l.head.samples, shape.1, shape.0
            )));
        }
    }
    if shape.1 == 0 || shape.0 == 0 {
        return Err(Error::Value(format!(
            "imaging lines carry {} channels x {} samples",
            shape.1, shape.0
        )));
    }
    Ok(shape)
}
