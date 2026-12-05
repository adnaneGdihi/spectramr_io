//! NRRD header (NRRD0001 to NRRD0005): a magic line, `field: value` lines, `#` comments, and a
//! blank line that ends the header; a detached header (`data file`) may end at EOF instead, as
//! the format allows. `key:=value` pairs carry no geometry and are skipped. Fields are
//! case-insensitive, and a repeated field raises. Refused rather than approximated: the bzip2,
//! hex and ascii encodings, and `data file` lists and printf patterns. A `space` other than LPS
//! or RAS gives no frame, so no affine. Fields this reader does not use (`kinds`,
//! `measurement frame`, ...) are ignored.

use super::body::Encoding;
use super::dtype::DType;
use super::error::{Error, Result};
use super::geometry::Frame;
use super::text_header::{read_line, text};
use std::io::BufRead;

#[derive(Clone, Debug, PartialEq)]
pub enum DataFile {
    /// The data follows the header in the same file.
    Inline,
    /// A file named relative to the header.
    Detached(String),
}

#[derive(Clone, Debug)]
pub struct Header {
    pub version: u8,
    pub dims: Vec<usize>,
    pub dtype: DType,
    pub encoding: Encoding,
    pub big_endian: bool,
    pub line_skip: u64,
    pub byte_skip: i64,
    pub data: DataFile,
    /// `None` when the `space` field is absent or names a frame this reader does not use.
    pub space: Option<Frame>,
    /// One entry per axis: the space direction, or `None` for a non-spatial axis (`none`).
    pub directions: Option<Vec<Option<Vec<f64>>>>,
    pub origin: Option<Vec<f64>>,
    /// Bytes through the blank line that ends the header.
    pub header_len: u64,
}

fn nrrd_type(name: &str) -> Result<DType> {
    Ok(match name.to_ascii_lowercase().as_str() {
        "int8" | "int8_t" | "signed char" => DType::I8,
        "uint8" | "uint8_t" | "uchar" | "unsigned char" => DType::U8,
        "int16" | "int16_t" | "short" | "short int" | "signed short" | "signed short int" => {
            DType::I16
        }
        "uint16" | "uint16_t" | "ushort" | "unsigned short" | "unsigned short int" => DType::U16,
        "int32" | "int32_t" | "int" | "signed int" => DType::I32,
        "uint32" | "uint32_t" | "uint" | "unsigned int" => DType::U32,
        "int64" | "int64_t" | "longlong" | "long long" | "long long int" | "signed long long" => {
            DType::I64
        }
        "uint64" | "uint64_t" | "ulonglong" | "unsigned long long" | "unsigned long long int" => {
            DType::U64
        }
        "float" => DType::F32,
        "double" => DType::F64,
        other => {
            return Err(Error::Unsupported(format!(
                "NRRD type {other:?} is not a scalar type this reader reads"
            )));
        }
    })
}

fn bad(field: &str, v: &str) -> Error {
    Error::Value(format!("NRRD {field}: {v:?} is malformed"))
}

fn ints(field: &str, v: &str, n: usize) -> Result<Vec<usize>> {
    let xs = v
        .split_whitespace()
        .map(|t| {
            t.parse::<usize>()
                .ok()
                .filter(|&x| x > 0)
                .ok_or_else(|| bad(field, v))
        })
        .collect::<Result<Vec<usize>>>()?;
    if xs.len() != n {
        return Err(bad(field, v));
    }
    Ok(xs)
}

/// `(a,b,c) (d,e,f) none`: one entry per axis.
pub fn vectors(v: &str) -> Result<Vec<Option<Vec<f64>>>> {
    let mut out = Vec::new();
    let mut rest = v.trim();
    while !rest.is_empty() {
        if let Some(r) = rest.strip_prefix("none") {
            if !r.is_empty() && !r.starts_with(char::is_whitespace) {
                return Err(bad("space directions", v));
            }
            out.push(None);
            rest = r.trim_start();
        } else if let Some(r) = rest.strip_prefix('(') {
            let (inner, after) = r.split_once(')').ok_or_else(|| bad("vector", v))?;
            let xs = inner
                .split(',')
                .map(|t| t.trim().parse::<f64>().ok().filter(|x| x.is_finite()))
                .collect::<Option<Vec<f64>>>()
                .ok_or_else(|| bad("vector", v))?;
            out.push(Some(xs));
            rest = after.trim_start();
        } else {
            return Err(bad("space directions", v));
        }
    }
    Ok(out)
}

fn frame(v: &str) -> Option<Frame> {
    match v.to_ascii_lowercase().as_str() {
        "left-posterior-superior" | "lps" => Some(Frame::Lps),
        "right-anterior-superior" | "ras" => Some(Frame::Ras),
        _ => None,
    }
}

/// Parse the header at the reader's position, leaving it at the first byte after the blank line.
pub fn parse<R: BufRead>(r: &mut R) -> Result<Header> {
    let mut consumed = 0usize;
    let magic = read_line(r, &mut consumed)?
        .ok_or_else(|| Error::Value("empty file is not NRRD".into()))?;
    let version = match magic.as_slice() {
        [b'N', b'R', b'R', b'D', b'0', b'0', b'0', d @ b'1'..=b'5'] => d - b'0',
        _ => {
            return Err(Error::Value(format!(
                "not NRRD: the first line is {:?}",
                String::from_utf8_lossy(&magic)
            )));
        }
    };
    let mut fields: Vec<(String, String)> = Vec::new();
    let mut seen = std::collections::HashSet::new();
    let mut at_eof = false;
    // A line ended in its terminator when read_line consumed more bytes than it returned.
    let mut ended = true;
    loop {
        let before = consumed;
        let Some(line) = read_line(r, &mut consumed)? else {
            at_eof = true;
            break;
        };
        ended = consumed - before > line.len();
        let s = text(&line)?;
        if s.is_empty() {
            break;
        }
        if s.starts_with('#') {
            continue;
        }
        let Some((k, v)) = s.split_once(':') else {
            return Err(Error::Value(format!(
                "NRRD header line is not `field: value`: {s:?}"
            )));
        };
        if v.starts_with('=') {
            continue;
        }
        let key = k.trim().to_ascii_lowercase();
        if !seen.insert(key.clone()) {
            return Err(Error::Value(format!("NRRD header repeats {key}")));
        }
        fields.push((key, v.trim().to_string()));
    }
    let get = |k: &str| fields.iter().find(|(x, _)| x == k).map(|(_, v)| v.as_str());
    let need = |k: &str| get(k).ok_or_else(|| Error::Value(format!("NRRD header lacks {k}")));

    let dim: usize = need("dimension")?
        .parse()
        .ok()
        .filter(|n| (1..=8).contains(n))
        .ok_or_else(|| Error::Value("NRRD dimension must be 1..=8".into()))?;
    let dims = ints("sizes", need("sizes")?, dim)?;
    let dtype = nrrd_type(need("type")?)?;
    let encoding = match need("encoding")?.to_ascii_lowercase().as_str() {
        "raw" => Encoding::Raw,
        "gzip" | "gz" => Encoding::Gzip,
        e @ ("bzip2" | "bz2" | "hex" | "ascii" | "text" | "txt") => {
            return Err(Error::Unsupported(format!(
                "encoding {e}: not read by this reader"
            )));
        }
        e => return Err(Error::Value(format!("unknown NRRD encoding {e:?}"))),
    };
    let big_endian = match get("endian") {
        Some(e) if e.eq_ignore_ascii_case("big") => true,
        Some(e) if e.eq_ignore_ascii_case("little") => false,
        Some(e) => {
            return Err(Error::Value(format!(
                "NRRD endian {e:?} is neither big nor little"
            )));
        }
        None if dtype.size() > 1 => {
            return Err(Error::Value(
                "NRRD endian is required for a multi-byte type".into(),
            ));
        }
        None => false,
    };
    let line_skip = match get("line skip") {
        Some(v) => v.parse::<u64>().map_err(|_| bad("line skip", v))?,
        None => 0,
    };
    let byte_skip = match get("byte skip") {
        Some(v) => v
            .parse::<i64>()
            .ok()
            .filter(|&b| b >= -1)
            .ok_or_else(|| bad("byte skip", v))?,
        None => 0,
    };
    let data = match get("data file").or_else(|| get("datafile")) {
        Some(v) if v.starts_with("LIST") || v.starts_with("list") || v.contains('%') => {
            return Err(Error::Unsupported(format!(
                "data file {v:?}: lists and printf patterns are not read"
            )));
        }
        Some(v) => DataFile::Detached(v.to_string()),
        None => DataFile::Inline,
    };
    if at_eof && data == DataFile::Inline {
        return Err(Error::Value(
            "NRRD header ends without the blank line that closes it".into(),
        ));
    }
    if at_eof && !ended {
        return Err(Error::Value(
            "NRRD header ends inside a line (truncated)".into(),
        ));
    }
    let space = get("space").and_then(frame);
    let directions = match get("space directions") {
        Some(v) => {
            let d = vectors(v)?;
            if d.len() != dim {
                return Err(bad("space directions", v));
            }
            Some(d)
        }
        None => None,
    };
    let origin = match get("space origin") {
        Some(v) => match vectors(v)?.as_slice() {
            [Some(o)] => Some(o.clone()),
            _ => return Err(bad("space origin", v)),
        },
        None => None,
    };
    Ok(Header {
        version,
        dims,
        dtype,
        encoding,
        big_endian,
        line_skip,
        byte_skip,
        data,
        space,
        directions,
        origin,
        header_len: consumed as u64,
    })
}
