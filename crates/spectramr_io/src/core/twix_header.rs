//! TWIX protocol header without any k-space: `spectramr.data.twix.parse_twix_header`, field for
//! field. The measurement is the last one of a multiraid (VD/VE) file, else the single VB one;
//! only the table, the header section and the first 192 bytes after it are read (`pread`), so the
//! cost does not depend on the file size.
//!
//! The header section is decoded as latin-1 and parsed as the Python owner does: the first
//! `### ASCCONV BEGIN ... ###` to the first `### ASCCONV END ###`, `key = value` lines split as
//! `str.splitlines` splits, values stripped of whitespace and quotes, a later duplicate key
//! replacing an earlier one. The coil count is `ushUsedChannels` of the first line header (VD
//! only, and not when that line is ACQEND), else the XProtocol `iMaxNoOfRxChannels` token.
//!
//! Difference from the owner: an integer beyond `i64` reads as absent here (Python holds it).

use super::error::{Error, Result};
use super::reader::Attr;
use std::collections::HashMap;
use std::fs::File;
use std::os::unix::fs::FileExt;
use std::path::Path;

const ENTRY: u64 = 152;
const LINE_HEAD: usize = 192;
const OFF_EVALMASK: usize = 40;
const OFF_CHANNELS: usize = 50;
const VD_ID_MAX: u32 = 10_000;
const VD_SCANS_MAX: u32 = 64;

/// `(is_vd, n_scans)` from the first eight bytes; `n_scans` is 1 for VB.
pub fn detect(file: &File, path: &Path) -> Result<(bool, u32)> {
    let head = read_upto(file, 0, 8)?;
    let Ok(h) = <[u8; 8]>::try_from(head.as_slice()) else {
        return Err(Error::Value(format!(
            "{}: file is too short to be a TWIX .dat (< 8 bytes)",
            path.display()
        )));
    };
    let first = u32::from_le_bytes([h[0], h[1], h[2], h[3]]);
    let second = u32::from_le_bytes([h[4], h[5], h[6], h[7]]);
    if first < VD_ID_MAX && (1..=VD_SCANS_MAX).contains(&second) {
        Ok((true, second))
    } else {
        Ok((false, 1))
    }
}

/// Up to `len` bytes from `off`; fewer at end of file, as `fh.read` gives.
fn read_upto(file: &File, off: u64, len: usize) -> Result<Vec<u8>> {
    let end = file.metadata()?.len();
    if off >= end {
        return Ok(Vec::new());
    }
    let len = len.min((end - off).min(usize::MAX as u64) as usize);
    let mut buf = vec![0u8; len];
    let mut got = 0;
    while got < len {
        match file.read_at(&mut buf[got..], off + got as u64) {
            Ok(0) => break,
            Ok(n) => got += n,
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => {}
            Err(e) => return Err(Error::Io(format!("twix read at {off}: {e}"))),
        }
    }
    buf.truncate(got);
    Ok(buf)
}

/// Python's `str.isspace` over latin-1.
fn is_ws(c: char) -> bool {
    matches!(c, '\t'..='\r' | '\x1c'..='\x1f' | ' ' | '\u{85}' | '\u{a0}')
}

fn py_float(s: &str) -> Option<f64> {
    let s = s.trim_matches(is_ws);
    if s.contains('_') {
        let b = s.as_bytes();
        let ok = (0..b.len()).all(|i| {
            b[i] != b'_'
                || (i > 0
                    && b[i - 1].is_ascii_digit()
                    && b.get(i + 1).is_some_and(u8::is_ascii_digit))
        });
        return if ok {
            s.replace('_', "").parse().ok()
        } else {
            None
        };
    }
    s.parse().ok()
}

fn py_int(s: &str) -> Option<i64> {
    let s = s.trim_matches(is_ws);
    let digits = s.strip_prefix(['+', '-']).unwrap_or(s);
    let b = digits.as_bytes();
    let ok = !b.is_empty()
        && b[0].is_ascii_digit()
        && b.iter().enumerate().all(|(i, c)| {
            c.is_ascii_digit()
                || (*c == b'_'
                    && b[i - 1].is_ascii_digit()
                    && b.get(i + 1).is_some_and(u8::is_ascii_digit))
        });
    if !ok {
        return None;
    }
    s.replace('_', "").parse().ok()
}

/// The `key -> value` map of the first ASCCONV block (empty when there is none).
fn ascconv(text: &str) -> (Vec<(String, String)>, HashMap<String, usize>) {
    let mut out: Vec<(String, String)> = Vec::new();
    let mut at: HashMap<String, usize> = HashMap::new();
    let Some(begin) = begin_end(text) else {
        return (out, at);
    };
    let body = &text[begin..];
    let body = body
        .find("### ASCCONV END ###")
        .map_or(body, |e| &body[..e]);
    for line in body.split(|c| {
        matches!(
            c,
            '\n' | '\r' | '\x0b' | '\x0c' | '\x1c'..='\x1e' | '\u{85}'
        )
    }) {
        let Some((k, v)) = line.split_once('=') else {
            continue;
        };
        let key = k.trim_matches(is_ws);
        if key.is_empty() {
            continue;
        }
        let value = v.trim_matches(is_ws).trim_matches('"').to_owned();
        match at.get(key) {
            Some(&i) => out[i].1 = value,
            None => {
                at.insert(key.to_owned(), out.len());
                out.push((key.to_owned(), value));
            }
        }
    }
    (out, at)
}

/// End of the first `### ASCCONV BEGIN[^\n]*###` match: the last `###` on that line.
fn begin_end(text: &str) -> Option<usize> {
    const BEGIN: &str = "### ASCCONV BEGIN";
    let mut from = 0;
    while let Some(i) = text[from..].find(BEGIN) {
        let start = from + i + BEGIN.len();
        let line_end = text[start..].find('\n').map_or(text.len(), |n| start + n);
        if let Some(j) = text[start..line_end].rfind("###") {
            return Some(start + j + 3);
        }
        from += i + 1;
    }
    None
}

/// `[float(v) * scale]` of `base[0]`, `base[1]`, ... sorted by index, else `None`.
fn indexed(entries: &[(String, String)], base: &str, scale: f64) -> Option<Vec<f64>> {
    let mut items: Vec<((usize, String), f64)> = Vec::new();
    for (key, value) in entries {
        let Some((b, rest)) = key.split_once('[') else {
            continue;
        };
        let Some(idx) = rest.strip_suffix(']') else {
            continue;
        };
        let plain = !b.is_empty()
            && b.bytes()
                .all(|c| c.is_ascii_alphabetic() || c == b'_' || c == b'.');
        if b != base || !plain || idx.is_empty() || !idx.bytes().all(|c| c.is_ascii_digit()) {
            continue;
        }
        if let Some(v) = py_float(value) {
            let z = idx.trim_start_matches('0');
            items.push(((z.len(), z.to_owned()), v * scale));
        }
    }
    if items.is_empty() {
        return None;
    }
    items.sort_by(|a, b| {
        a.0.cmp(&b.0)
            .then(a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal))
    });
    Some(items.into_iter().map(|(_, v)| v).collect())
}

/// `iMaxNoOfRxChannels"\s*>\s*\{\s*(\d+)`, first match.
fn xprotocol_coils(text: &str) -> Option<i64> {
    const KEY: &str = "iMaxNoOfRxChannels\"";
    let skip = |s: &str| -> usize { s.len() - s.trim_start_matches(is_ws).len() };
    let mut from = 0;
    while let Some(i) = text[from..].find(KEY) {
        let mut r = &text[from + i + KEY.len()..];
        r = &r[skip(r)..];
        if let Some(t) = r.strip_prefix('>') {
            r = &t[skip(t)..];
            if let Some(t) = r.strip_prefix('{') {
                let t = &t[skip(t)..];
                let n = t.bytes().take_while(u8::is_ascii_digit).count();
                if n > 0 {
                    return t[..n].parse().ok();
                }
            }
        }
        from += i + 1;
    }
    None
}

fn sequence(raw: Option<&str>) -> Option<String> {
    let raw = raw.filter(|r| !r.is_empty())?;
    let tail = raw.trim_matches(is_ws).rsplit(['\\', '/']).next()?;
    (!tail.is_empty()).then(|| tail.to_lowercase())
}

fn opt<T>(v: Option<T>, f: impl FnOnce(T) -> Attr) -> Attr {
    v.map_or(Attr::None, f)
}

fn floats(v: Option<Vec<f64>>) -> Attr {
    opt(v, |v| Attr::List(v.into_iter().map(Attr::Float).collect()))
}

/// The `TwixHeader` fields as attrs, in the dataclass order.
pub fn header(path: &Path) -> Result<Vec<(String, Attr)>> {
    let file = File::open(path)?;
    let len = file.metadata()?.len();
    let (vd, n_scans) = detect(&file, path)?;
    let (base, n_meas) = if vd {
        let count = u64::from(n_scans).min(len.saturating_sub(8) / ENTRY);
        if count == 0 {
            return Err(Error::Value(format!(
                "{}: VD measurement table is empty",
                path.display()
            )));
        }
        let at = 8 + ENTRY * (count - 1) + 8;
        let off = read_upto(&file, at, 8)?;
        let off = u64::from_le_bytes(off.try_into().unwrap_or([0; 8]));
        (off, count)
    } else {
        (0, 1)
    };
    let word = read_upto(&file, base, 4)?;
    let Ok(word) = <[u8; 4]>::try_from(word.as_slice()) else {
        return Err(Error::Value(format!(
            "{}: TWIX header section is truncated (no length word)",
            path.display()
        )));
    };
    let hdr_len = u64::from(u32::from_le_bytes(word));
    let payload = read_upto(
        &file,
        base.saturating_add(4),
        hdr_len.saturating_sub(4) as usize,
    )?;
    let text: String = payload.iter().map(|&b| char::from(b)).collect();
    if !text.contains("ASCCONV") {
        return Err(Error::Value(format!(
            "{}: not a TWIX .dat: no ASCCONV protocol block found in the header section",
            path.display()
        )));
    }
    let used = if vd {
        let head = read_upto(&file, base.saturating_add(hdr_len), LINE_HEAD)?;
        let acqend = head.len() == LINE_HEAD && head[OFF_EVALMASK] & 1 != 0;
        let n = u16::from_le_bytes([
            head.get(OFF_CHANNELS).copied().unwrap_or(0),
            head.get(OFF_CHANNELS + 1).copied().unwrap_or(0),
        ]);
        (head.len() == LINE_HEAD && !acqend && n != 0).then_some(i64::from(n))
    } else {
        None
    };
    let (entries, at) = ascconv(&text);
    let get = |k: &str| at.get(k).map(|&i| entries[i].1.as_str());
    let base_res = get("sKSpace.lBaseResolution").and_then(py_int);
    let pe = get("sKSpace.lPhaseEncodingLines").and_then(py_int);
    let matrix = base_res
        .zip(pe)
        .map(|(b, p)| Attr::List(vec![Attr::Int(b), Attr::Int(p)]));
    Ok(vec![
        (
            "version".into(),
            Attr::Str(if vd { "vd" } else { "vb" }.into()),
        ),
        ("n_measurements".into(), Attr::Int(n_meas as i64)),
        (
            "field_strength_t".into(),
            opt(
                get("sProtConsistencyInfo.flNominalB0").and_then(py_float),
                Attr::Float,
            ),
        ),
        (
            "sequence".into(),
            opt(sequence(get("tSequenceFileName")), Attr::Str),
        ),
        (
            "n_coils".into(),
            opt(used.or_else(|| xprotocol_coils(&text)), Attr::Int),
        ),
        ("matrix".into(), matrix.unwrap_or(Attr::None)),
        (
            "n_contrasts".into(),
            opt(get("lContrasts").and_then(py_int), Attr::Int),
        ),
        ("te_ms".into(), floats(indexed(&entries, "alTE", 1e-3))),
        ("tr_ms".into(), floats(indexed(&entries, "alTR", 1e-3))),
        (
            "flip_deg".into(),
            floats(indexed(&entries, "adFlipAngleDegree", 1.0)),
        ),
        ("vendor".into(), Attr::Str("Siemens".into())),
    ])
}
