//! GIFTI `DataArray` reader: the first array of a `.gii` as nibabel's `gii.darrays[0].data`
//! gives it, cast to float32. Encodings ASCII, Base64Binary, GZipBase64Binary (a zlib stream, as
//! the standard names it) and ExternalFileBinary; datatypes uint8/int8/int16/uint16/int32/uint32/
//! int64/uint64/float32/float64; `Endian` and `ArrayIndexingOrder` are honoured.
//!
//! Peak memory: the text of the first array (the file is read only up to its `</DataArray>`),
//! its decoded bytes and the float32 output; ASCII holds the text and the output only.
//! Differences from nibabel, each pinned in `tests/test_gifti.py`: every `DataArray` attribute
//! the shape and decoding need must be present (nibabel defaults them); an external file must be a
//! relative path below the `.gii`'s directory; gzip-compressed `.gii.gz` raises; ASCII text of
//! several lines with `ColumnMajorOrder` raises (nibabel reads its lines as rows); an unknown
//! encoding, datatype or order raises.

use super::base64;
use super::dtype::DType;
use super::error::{Error, Result};
use super::f32_decode::decode;
use super::gifti_spec::{Encoding, Spec, bad, spec};
use super::limits::{inflate_bound, try_zeroed};
use super::staged;
use super::xml_scan::{Attrs, Event, Scanner};
use std::borrow::Cow;
use std::fs::File;
use std::io::Read;
use std::os::unix::fs::FileExt;
use std::path::{Component, Path};

pub struct Surface {
    pub shape: Vec<usize>,
    /// The values are in column-major order (`ColumnMajorOrder`), else row-major.
    pub fortran: bool,
    pub data: Vec<f32>,
}

/// The file's bytes up to and including its first `</DataArray>`, or all of it without one.
fn through_first_data_array(mut file: &File) -> Result<Vec<u8>> {
    const END: &[u8] = b"</DataArray>";
    let (mut buf, mut chunk) = (Vec::new(), vec![0u8; 1 << 20]);
    loop {
        let n = file.read(&mut chunk)?;
        if n == 0 {
            return Ok(buf);
        }
        let mut at = buf.len().saturating_sub(END.len() - 1);
        buf.extend_from_slice(&chunk[..n]);
        while let Some(i) = buf[at..].iter().position(|&b| b == b'<') {
            at += i;
            if buf[at..].starts_with(END) {
                buf.truncate(at + END.len());
                return Ok(buf);
            }
            at += 1;
        }
    }
}

/// The first `DataArray`'s attributes and the character data of its `Data`.
fn first_array(text: &str) -> Result<(Attrs<'_>, Cow<'_, str>)> {
    let (mut attrs, mut data, mut in_data) = (None, None::<Cow<str>>, false);
    for ev in Scanner::new(text) {
        match ev? {
            Event::Start {
                name: "DataArray",
                empty: true,
                ..
            } if attrs.is_none() => {
                return bad("the first DataArray is empty".into());
            }
            Event::Start {
                name: "DataArray",
                attrs: a,
                ..
            } if attrs.is_none() => attrs = Some(a),
            Event::Start { name: "Data", .. } if attrs.is_some() => {
                in_data = true;
                data.get_or_insert(Cow::Borrowed(""));
            }
            Event::Text(t) if in_data => match data.as_mut() {
                Some(d) if d.is_empty() => *d = t,
                Some(d) => d.to_mut().push_str(&t),
                None => {}
            },
            Event::End("Data") => in_data = false,
            Event::End("DataArray") if attrs.is_some() => break,
            _ => {}
        }
    }
    match (attrs, data) {
        (Some(a), Some(d)) => Ok((a, d)),
        (Some(_), None) => bad("the first DataArray has no Data element".into()),
        _ => bad("the file has no DataArray".into()),
    }
}

fn ascii_values(text: &str, s: &Spec, count: usize) -> Result<Vec<f32>> {
    let mut out = Vec::new();
    out.try_reserve_exact(count.min(text.len() / 2 + 1))
        .or_else(|_| bad("out of memory".into()))?;
    let float = matches!(s.dtype, DType::F32 | DType::F64);
    let (lo, hi) = s.dtype.int_range().unwrap_or((0, 0));
    for tok in text.split_ascii_whitespace() {
        out.push(if float {
            tok.parse::<f64>()
                .or_else(|_| bad(format!("{tok:?} is not a number")))? as f32
        } else {
            let v: i128 = tok
                .parse()
                .or_else(|_| bad(format!("{tok:?} is not an integer")))?;
            if v < lo || v > hi {
                return bad(format!("{v} is outside {}", s.dtype.name()));
            }
            v as f32
        });
    }
    if out.len() != count {
        return bad(format!(
            "Data holds {} values, the dimensions declare {count}",
            out.len()
        ));
    }
    Ok(out)
}

/// An external file named `name`, which must stay below `dir`.
fn external(dir: &Path, name: &str) -> Result<File> {
    let rel = Path::new(name);
    let plain = !name.is_empty() && rel.components().all(|c| matches!(c, Component::Normal(_)));
    if !plain {
        return bad(format!(
            "ExternalFileName {name:?} must be a relative path with no '..'"
        ));
    }
    let dir = if dir.as_os_str().is_empty() {
        Path::new(".")
    } else {
        dir
    };
    let (root, full) = (dir.canonicalize()?, dir.join(rel).canonicalize()?);
    if !full.starts_with(&root) {
        return bad(format!(
            "ExternalFileName {name:?} resolves outside {}",
            root.display()
        ));
    }
    Ok(staged::open(&full)?)
}

fn raw_bytes(text: &str, s: &Spec, size: usize, path: &Path) -> Result<Vec<u8>> {
    match s.encoding {
        Encoding::External => {
            let (name, off) = s.file.as_ref().expect("an external spec names its file");
            let f = external(path.parent().unwrap_or(Path::new("")), name)?;
            let have = f.metadata()?.len();
            if off.checked_add(size as u64).is_none_or(|e| e > have) {
                return bad(format!(
                    "{name} holds fewer than {size} bytes after offset {off}"
                ));
            }
            let mut raw = try_zeroed::<u8>(size, "the external data")?;
            f.read_exact_at(&mut raw, *off)?;
            Ok(raw)
        }
        Encoding::Base64 => base64::decode(text.as_bytes()),
        _ => {
            let packed = base64::decode(text.as_bytes())?;
            if size as u64 > inflate_bound(packed.len() as u64) {
                return bad(format!(
                    "{} compressed bytes cannot inflate to {size}",
                    packed.len()
                ));
            }
            let mut raw = try_zeroed::<u8>(size, "the inflated data")?;
            let n = libdeflater::Decompressor::new()
                .zlib_decompress(&packed, &mut raw)
                .or_else(|e| {
                    bad(format!(
                        "the zlib stream is not valid for {size} bytes: {e}"
                    ))
                })?;
            if n != size {
                return bad(format!("the zlib stream holds {n} bytes, expected {size}"));
            }
            Ok(raw)
        }
    }
}

/// The first `DataArray` of the GIFTI file at `path` as float32.
pub fn read_gifti(path: &Path) -> Result<Surface> {
    let file = staged::open(path)?;
    let mut magic = [0u8; 2];
    if file.read_at(&mut magic, 0)? == 2 && magic == [0x1f, 0x8b] {
        return Err(Error::Unsupported(
            "a gzip-compressed GIFTI is not supported".into(),
        ));
    }
    let head = through_first_data_array(&file)?;
    let text = std::str::from_utf8(&head).or_else(|_| bad("the file is not UTF-8".into()))?;
    let (attrs, data) = first_array(text)?;
    let s = spec(&attrs)?;
    let count = s.dims.iter().try_fold(1usize, |n, &d| n.checked_mul(d));
    let size = count.and_then(|n| n.checked_mul(s.dtype.size()));
    let (Some(count), Some(size)) = (count, size) else {
        return bad(format!("dimensions {:?} overflow", s.dims));
    };
    let values = if s.encoding == Encoding::Ascii {
        // nibabel reads the text lines as rows whatever the order, so several lines of a
        // column-major array mean something other than their token order.
        let lines = data.lines().filter(|l| !l.trim().is_empty()).count();
        if s.fortran && s.dims.len() > 1 && lines > 1 {
            let msg = "ASCII with ColumnMajorOrder over several lines is ambiguous";
            return Err(Error::Unsupported(msg.into()));
        }
        ascii_values(&data, &s, count)?
    } else {
        let raw = raw_bytes(&data, &s, size, path)?;
        if raw.len() != size {
            return bad(format!(
                "Data holds {} bytes, the dimensions declare {size}",
                raw.len()
            ));
        }
        decode(s.dtype, &raw, s.big_endian, false)?
    };
    Ok(Surface {
        shape: s.dims,
        fortran: s.fortran,
        data: values,
    })
}

#[cfg(test)]
#[path = "gifti_refusal_tests.rs"]
mod refusal_tests;
#[cfg(test)]
#[path = "gifti_tests.rs"]
mod tests;
