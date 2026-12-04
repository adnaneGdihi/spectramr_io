//! MetaImage header: `key = value` lines (keys are case-insensitive), closed by `ElementDataFile`,
//! the key MetaIO requires last. Keys this reader does not use are ignored, as MetaIO allows user
//! fields. Refused rather than approximated: ASCII data, multi-channel elements (a two-channel
//! float is complex to ITK and a 2-vector to others, and the file cannot say which), `Rotation`
//! (not verified against MetaIO), and `MET_LONG`/`MET_ULONG` (platform-dependent width).

use super::body::Encoding;
use super::dtype::DType;
use super::error::{Error, Result};
use super::text_header::{read_line, text};
use std::io::BufRead;

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum DataFile {
    /// The data follows the header in the same file.
    Local,
    /// A file named relative to the header.
    External(String),
}

#[derive(Clone, Debug)]
pub struct Header {
    pub dims: Vec<usize>,
    pub dtype: DType,
    pub big_endian: bool,
    pub spacing: Vec<f64>,
    pub offset: Vec<f64>,
    /// `ndims x ndims`, row-major; row `k` is the physical direction of index axis `k`.
    pub transform: Vec<f64>,
    pub center: Vec<f64>,
    pub orientation: Option<String>,
    pub encoding: Encoding,
    pub packed: Option<u64>,
    pub data: DataFile,
    /// Bytes through the `ElementDataFile` line.
    pub header_len: u64,
    /// `HeaderSize` of an external raw file: bytes to skip, or -1 for data at the end.
    pub header_size: Option<i64>,
}

fn bad(key: &str, v: &str) -> Error {
    Error::Value(format!("MetaImage {key} = {v:?} is malformed"))
}

fn boolean(key: &str, v: &str) -> Result<bool> {
    match v.to_ascii_lowercase().as_str() {
        "true" | "1" => Ok(true),
        "false" | "0" => Ok(false),
        _ => Err(bad(key, v)),
    }
}

fn lookup<'a>(fields: &'a [(String, String)], k: &str) -> Option<&'a str> {
    fields.iter().find(|(x, _)| x == k).map(|(_, v)| v.as_str())
}

/// The value of a key that has synonyms. Every spelling present must parse to the same value:
/// disagreement raises, agreement is accepted (ITK reads `Origin`, `Position` and `Offset` alike).
fn synonym<T: PartialEq>(
    fields: &[(String, String)],
    names: &[&str],
    parse: impl Fn(&str) -> Result<T>,
) -> Result<Option<T>> {
    let mut found: Option<T> = None;
    for n in names {
        if let Some(v) = lookup(fields, n) {
            let x = parse(v)?;
            if found.as_ref().is_some_and(|f| *f != x) {
                return Err(Error::Value(format!(
                    "MetaImage gives {} conflicting values",
                    names.join(" and ")
                )));
            }
            found = Some(x);
        }
    }
    Ok(found)
}

fn floats(key: &str, v: &str, n: usize) -> Result<Vec<f64>> {
    let xs = v
        .split_whitespace()
        .map(|t| t.parse::<f64>().map_err(|_| bad(key, v)))
        .collect::<Result<Vec<f64>>>()?;
    if xs.len() != n || xs.iter().any(|x| !x.is_finite()) {
        return Err(bad(key, v));
    }
    Ok(xs)
}

fn sizes(key: &str, v: &str, n: usize) -> Result<Vec<usize>> {
    let xs = v
        .split_whitespace()
        .map(|t| {
            t.parse::<usize>()
                .ok()
                .filter(|&x| x > 0)
                .ok_or_else(|| bad(key, v))
        })
        .collect::<Result<Vec<usize>>>()?;
    if xs.len() != n {
        return Err(bad(key, v));
    }
    Ok(xs)
}

/// MetaIO's element type names; the width of each is fixed by its name.
pub fn met_type(name: &str) -> Result<DType> {
    Ok(match name.to_ascii_uppercase().as_str() {
        "MET_CHAR" => DType::I8,
        "MET_UCHAR" => DType::U8,
        "MET_SHORT" => DType::I16,
        "MET_USHORT" => DType::U16,
        "MET_INT" => DType::I32,
        "MET_UINT" => DType::U32,
        "MET_LONG_LONG" => DType::I64,
        "MET_ULONG_LONG" => DType::U64,
        "MET_FLOAT" => DType::F32,
        "MET_DOUBLE" => DType::F64,
        "MET_LONG" | "MET_ULONG" => {
            return Err(Error::Unsupported(
                "MET_LONG and MET_ULONG have a platform-dependent width; refused, not guessed"
                    .into(),
            ));
        }
        other => {
            return Err(Error::Unsupported(format!(
                "ElementType {other}: only MET_CHAR..MET_DOUBLE, MET_LONG_LONG and MET_ULONG_LONG are read"
            )));
        }
    })
}

/// Parse the header at the reader's position, leaving it at the first byte after the header.
pub fn parse<R: BufRead>(r: &mut R) -> Result<Header> {
    let mut consumed = 0usize;
    let mut fields: Vec<(String, String)> = Vec::new();
    let mut seen = std::collections::HashSet::new();
    loop {
        let Some(line) = read_line(r, &mut consumed)? else {
            return Err(Error::Value(
                "MetaImage header ends before ElementDataFile".into(),
            ));
        };
        let s = text(&line)?;
        if s.trim().is_empty() {
            continue;
        }
        let Some((k, v)) = s.split_once('=') else {
            return Err(Error::Value(format!(
                "MetaImage header line is not `key = value`: {s:?}"
            )));
        };
        let key = k.trim().to_ascii_lowercase();
        if !seen.insert(key.clone()) {
            return Err(Error::Value(format!("MetaImage header repeats {key}")));
        }
        let last = key == "elementdatafile";
        fields.push((key, v.trim().to_string()));
        if last {
            break;
        }
    }
    let get = |k: &str| lookup(&fields, k);
    let need = |k: &str| get(k).ok_or_else(|| Error::Value(format!("MetaImage header lacks {k}")));

    if let Some(o) = get("objecttype")
        && !o.eq_ignore_ascii_case("image")
    {
        return Err(Error::Unsupported(format!("ObjectType {o} (only Image)")));
    }
    if let Some(b) = get("binarydata")
        && !boolean("BinaryData", b)?
    {
        return Err(Error::Unsupported(
            "ASCII MetaImage data (BinaryData = False)".into(),
        ));
    }
    if get("rotation").is_some() {
        return Err(Error::Unsupported(
            "Rotation: ITK refuses it too (SimpleITK 2.5.8 throws); refused here".into(),
        ));
    }
    if let Some(c) = get("elementnumberofchannels")
        && c.parse::<usize>().ok() != Some(1)
    {
        return Err(Error::Unsupported(format!(
            "ElementNumberOfChannels = {c}: multi-channel elements are not read"
        )));
    }
    let ndims: usize = need("ndims")?
        .parse()
        .ok()
        .filter(|n| (1..=8).contains(n))
        .ok_or_else(|| Error::Value("MetaImage NDims must be 1..=8".into()))?;
    let dims = sizes("DimSize", need("dimsize")?, ndims)?;
    let dtype = met_type(need("elementtype")?)?;
    let big_endian = synonym(
        &fields,
        &["elementbyteordermsb", "binarydatabyteordermsb"],
        |v| boolean("ElementByteOrderMSB", v),
    )?
    .unwrap_or(false);
    let spacing = synonym(&fields, &["elementspacing", "elementsize"], |v| {
        floats("ElementSpacing", v, ndims)
    })?
    .unwrap_or_else(|| vec![1.0; ndims]);
    let offset = synonym(&fields, &["offset", "position", "origin"], |v| {
        floats("Offset", v, ndims)
    })?
    .unwrap_or_else(|| vec![0.0; ndims]);
    let transform = synonym(&fields, &["transformmatrix", "orientation"], |v| {
        floats("TransformMatrix", v, ndims * ndims)
    })?
    .unwrap_or_else(|| {
        (0..ndims * ndims)
            .map(|i| if i / ndims == i % ndims { 1.0 } else { 0.0 })
            .collect()
    });
    let center = match get("centerofrotation") {
        Some(v) => floats("CenterOfRotation", v, ndims)?,
        None => vec![0.0; ndims],
    };
    let compressed = match get("compresseddata") {
        Some(v) => boolean("CompressedData", v)?,
        None => false,
    };
    let packed = match get("compresseddatasize") {
        Some(v) if compressed => Some(v.parse::<u64>().map_err(|_| bad("CompressedDataSize", v))?),
        Some(v) => {
            return Err(Error::Value(format!(
                "CompressedDataSize = {v} without CompressedData"
            )));
        }
        None => None,
    };
    let data_name = need("elementdatafile")?;
    let data = if data_name.eq_ignore_ascii_case("local") {
        DataFile::Local
    } else if data_name.starts_with("LIST") || data_name.contains('%') {
        return Err(Error::Unsupported(format!(
            "ElementDataFile {data_name:?}: file lists and printf patterns are not read"
        )));
    } else {
        DataFile::External(data_name.to_string())
    };
    let header_size = match get("headersize") {
        None => None,
        Some(v) => {
            let n: i64 = v.parse().map_err(|_| bad("HeaderSize", v))?;
            if n < -1 {
                return Err(bad("HeaderSize", v));
            }
            if data == DataFile::Local {
                return Err(Error::Unsupported(
                    "HeaderSize with ElementDataFile LOCAL: ITK's reading is not a defined contract; refused".into(),
                ));
            }
            if compressed && n != 0 {
                return Err(Error::Unsupported(
                    "HeaderSize with compressed data: the offset would apply to the stream; refused".into(),
                ));
            }
            Some(n)
        }
    };
    Ok(Header {
        dims,
        dtype,
        big_endian,
        spacing,
        offset,
        transform,
        center,
        orientation: get("anatomicalorientation").map(str::to_string),
        encoding: if compressed {
            Encoding::Zlib
        } else {
            Encoding::Raw
        },
        packed,
        data,
        header_len: consumed as u64,
        header_size,
    })
}
