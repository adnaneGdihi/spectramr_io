//! TWIX file level: the layout (VB, or VD/VE behind a multiraid table), the measurement byte
//! ranges, each measurement's header, and the few protocol scalars the reader reports.
//!
//! Detection is twixtools `helpers.idea_version_check`: the first two uint32 are
//! `(hdSize, count)` with `hdSize < 10000` and `count <= 64` for a multiraid file, otherwise a VB
//! file whose first uint32 is the header length. The multiraid entries (152 bytes each from byte
//! 8: measId, fileId, off u64, len u64, names) follow mapVBVD and twixtools `hdr_def.py`. A
//! zero-length entry is read to end of file only for a single-measurement file, as twixtools does.
//!
//! The header is `hdr_len` (u32), a count (u32), then `name\0 + u32 length + text` buffers
//! (twixtools `parse_twix_hdr`). The protocol scalars are the ASCCONV `key = value` lines
//! (`sKSpace.lBaseResolution`, `alTR[0]`, ...) found anywhere in that text; a key that is missing
//! or not a number is `None`. Nothing else of the XProtocol is parsed.

use super::error::{Error, Result};
use std::fs::File;
use std::os::unix::fs::FileExt;

/// A measurement's byte range in the file.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Measurement {
    pub off: u64,
    pub len: u64,
}

/// Largest measurement header accepted; a real protocol is a few hundred kilobytes.
pub const MAX_HEADER: u64 = 64 << 20;

pub fn pread(file: &File, off: u64, buf: &mut [u8]) -> Result<()> {
    file.read_exact_at(buf, off)
        .map_err(|e| Error::Io(format!("twix read of {} bytes at {off}: {e}", buf.len())))
}

fn u32_at(file: &File, off: u64) -> Result<u32> {
    let mut b = [0u8; 4];
    pread(file, off, &mut b)?;
    Ok(u32::from_le_bytes(b))
}

/// `(is_vd, measurements)`. A VB file is one measurement spanning the file.
pub fn locate(file: &File, file_len: u64) -> Result<(bool, Vec<Measurement>)> {
    if file_len < 8 {
        return Err(Error::Value(format!(
            "file of {file_len} bytes is too short for a TWIX header"
        )));
    }
    let (first, second) = (u32_at(file, 0)?, u32_at(file, 4)?);
    if first >= 10_000 || second > 64 {
        return Ok((
            false,
            vec![Measurement {
                off: 0,
                len: file_len,
            }],
        ));
    }
    let count = u64::from(second);
    if count == 0 {
        return Err(Error::Value(
            "multiraid TWIX file lists no measurement".into(),
        ));
    }
    let table_end = 8 + 152 * count;
    if table_end > file_len {
        return Err(Error::Value(format!(
            "multiraid table of {count} entries ends at {table_end}, past the file's {file_len} bytes"
        )));
    }
    let mut out = Vec::with_capacity(count as usize);
    for k in 0..count {
        let at = 8 + 152 * k;
        let mut entry = [0u8; 24];
        pread(file, at, &mut entry)?;
        let off = u64::from_le_bytes(entry[8..16].try_into().unwrap_or([0; 8]));
        let mut len = u64::from_le_bytes(entry[16..24].try_into().unwrap_or([0; 8]));
        if off > file_len {
            return Err(Error::Value(format!(
                "measurement {k} starts at {off}, past the file's {file_len} bytes"
            )));
        }
        if len == 0 {
            if count != 1 {
                return Err(Error::Value(format!("measurement {k} has zero length")));
            }
            len = file_len - off;
        }
        if off.checked_add(len).is_none_or(|end| end > file_len) {
            return Err(Error::Value(format!(
                "measurement {k} ({off}+{len} bytes) runs past the file's {file_len} bytes"
            )));
        }
        out.push(Measurement { off, len });
    }
    Ok((true, out))
}

/// The measurement header bytes: `hdr_len` from the measurement start, which is also where its
/// first line begins.
pub fn read_header(file: &File, m: Measurement) -> Result<Vec<u8>> {
    let hdr_len = u64::from(u32_at(file, m.off)?);
    if hdr_len < 8 || hdr_len > m.len || hdr_len > MAX_HEADER {
        return Err(Error::Value(format!(
            "measurement header length {hdr_len} is outside 8..={} bytes",
            m.len.min(MAX_HEADER)
        )));
    }
    let mut text = vec![0u8; hdr_len as usize];
    pread(file, m.off, &mut text)?;
    Ok(text)
}

/// The protocol scalars the reader reports; `None` when the key is absent or not a number.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Protocol {
    pub base_resolution: Option<i64>,
    pub readout_fov_mm: Option<f64>,
    pub phase_fov_mm: Option<f64>,
    pub tr_us: Option<i64>,
    pub te_us: Option<i64>,
    pub flip_deg: Option<f64>,
    pub field_strength_t: Option<f64>,
}

/// First `key = value` line for each wanted key, with the value parsed as `T`.
fn find<T: std::str::FromStr>(lines: &[(&str, &str)], key: &str) -> Option<T> {
    lines
        .iter()
        .find(|(k, _)| *k == key)
        .and_then(|(_, v)| v.parse().ok())
}

pub fn protocol(text: &[u8]) -> Protocol {
    let body = String::from_utf8_lossy(text);
    let pairs: Vec<(&str, &str)> = body
        .lines()
        .filter_map(|l| l.split_once('='))
        .map(|(k, v)| (k.trim(), v.trim()))
        .collect();
    Protocol {
        base_resolution: find(&pairs, "sKSpace.lBaseResolution"),
        readout_fov_mm: find(&pairs, "sSliceArray.asSlice[0].dReadoutFOV"),
        phase_fov_mm: find(&pairs, "sSliceArray.asSlice[0].dPhaseFOV"),
        tr_us: find(&pairs, "alTR[0]"),
        te_us: find(&pairs, "alTE[0]"),
        flip_deg: find(&pairs, "adFlipAngleDegree[0]"),
        field_strength_t: find(&pairs, "sProtConsistencyInfo.flNominalB0"),
    }
}

/// The first buffer called `name` of a header section's table (`count` u32, then `name\0 + u32
/// length + text` per buffer, as `payload` after the section's length word); `None` when the
/// payload is not a well-formed table or holds no such buffer.
pub fn named_buffer<'a>(payload: &'a [u8], name: &[u8]) -> Option<&'a [u8]> {
    let count = u32::from_le_bytes(payload.get(..4)?.try_into().ok()?) as usize;
    if count == 0 || count > 64 {
        return None;
    }
    let (mut pos, mut found) = (4usize, None);
    for _ in 0..count {
        let nul = payload.get(pos..)?.iter().position(|&b| b == 0)?;
        let label = &payload[pos..pos + nul];
        if nul == 0 || nul > 64 || !label.iter().all(u8::is_ascii_graphic) {
            return None;
        }
        let at = pos + nul + 1;
        let len = u32::from_le_bytes(payload.get(at..at + 4)?.try_into().ok()?) as usize;
        let end = (at + 4).checked_add(len)?;
        let body = payload.get(at + 4..end)?;
        if label == name && found.is_none() {
            found = Some(body);
        }
        pos = end;
    }
    found
}
