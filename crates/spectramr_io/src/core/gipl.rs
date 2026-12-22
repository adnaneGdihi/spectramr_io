//! GIPL (`.gipl`, or gzip-compressed `.gipl.gz`) as a `Reader`: the whole volume or a NumPy basic
//! index of it, in file axis order (x first) and Fortran layout, so the stored bytes are the
//! array with no transpose. Samples are big-endian and converted to native.
//!
//! The 256-byte big-endian header is `dims[4]` u16, image type u16, `pixdim[4]` f32, a text line,
//! a 20-float matrix, two flag bytes, min and max f64, `origin[4]` f64 at byte 204, four f32
//! (pixel offset and calibration, two user fields) and the magic number at byte 252. As in ITK
//! (`itkGiplImageIO`, read through SimpleITK 2.5): the dimension is 4 when `dims[3] > 1`, else 3
//! when `dims[2] > 0`, else 2; the matrix, flags, min, max and calibration are not read; a
//! negative `pixdim` is a flip of that axis (spacing `|pixdim|`, direction -1), so the affine
//! column is `pixdim` itself; the frame is LPS. Type codes read: 1 and 8 (uint8), 7 (int8), 15
//! (int16), 16 (uint16), 64 (float32), 65 (float64); the 32-bit integer codes 31 and 32 are
//! refused as ITK refuses them. A gzip stream is detected by its magic, not by the name.
//!
//! Differences from ITK, each pinned in `tests/test_gipl.py`: a body shorter than the header
//! declares raises (ITK returns the short read); an empty axis, a zero or non-finite `pixdim` and
//! a 4-D header with `dims[2] == 0` raise; a 4-D file has `affine = None`.
//!
//! Peak memory: the output plus the body's streaming window (see `body.rs`).

use super::body::{Body, Encoding, Span, Stored};
use super::dtype::DType;
use super::error::{Error, Result};
use super::geometry::{Frame, affine, affine_attr};
use super::reader::{Attr, Attrs, Layout, Order, Reader, shape_attr};
use super::select::Selector;
use super::volume_gather::{Pick, pick};
use super::volume_select::element_count;
use flate2::read::MultiGzDecoder;
use std::fs::File;
use std::io::Read;
use std::os::unix::fs::FileExt;
use std::path::Path;

pub const HEADER: usize = 256;
const MAGIC: [u32; 2] = [719_555_000, 4_026_526_128];

#[derive(Debug, PartialEq)]
pub struct Header {
    pub dims: Vec<usize>,
    pub dtype: DType,
    /// `pixdim` as stored; a negative entry flips its axis.
    pub pixdim: Vec<f64>,
    pub origin: Vec<f64>,
}

fn be_f32(b: &[u8], at: usize) -> f64 {
    f64::from(f32::from_be_bytes([b[at], b[at + 1], b[at + 2], b[at + 3]]))
}

fn be_f64(b: &[u8], at: usize) -> f64 {
    f64::from_be_bytes(b[at..at + 8].try_into().unwrap_or([0; 8]))
}

/// The header of the 256 bytes `b`; `name` is the file named by every error.
pub fn parse(b: &[u8; HEADER], name: &str) -> Result<Header> {
    let magic = u32::from_be_bytes([b[252], b[253], b[254], b[255]]);
    if !MAGIC.contains(&magic) {
        return Err(Error::Value(format!(
            "{name}: not a GIPL file (magic number {magic}, expected one of {MAGIC:?})"
        )));
    }
    let d: Vec<usize> = (0..4)
        .map(|i| usize::from(u16::from_be_bytes([b[2 * i], b[2 * i + 1]])))
        .collect();
    let code = u16::from_be_bytes([b[8], b[9]]);
    let dtype = match code {
        1 | 8 => DType::U8,
        7 => DType::I8,
        15 => DType::I16,
        16 => DType::U16,
        64 => DType::F32,
        65 => DType::F64,
        31 | 32 | 144 | 160 | 192 | 193 => {
            return Err(Error::Unsupported(format!(
                "{name}: GIPL image type {code} is not read (ITK reads uint8, int8, int16, uint16, float32 and float64)"
            )));
        }
        _ => {
            return Err(Error::Value(format!(
                "{name}: unknown GIPL image type code {code}"
            )));
        }
    };
    let n = if d[3] > 1 {
        if d[2] == 0 {
            return Err(Error::Value(format!(
                "{name}: 4-D GIPL header with a zero z size"
            )));
        }
        4
    } else if d[2] > 0 {
        3
    } else {
        2
    };
    if d[..n].contains(&0) {
        return Err(Error::Value(format!(
            "{name}: GIPL image has an empty axis, dims {:?}",
            &d[..n]
        )));
    }
    let pixdim: Vec<f64> = (0..n).map(|i| be_f32(b, 10 + 4 * i)).collect();
    if let Some(p) = pixdim.iter().find(|p| !p.is_finite() || **p == 0.0) {
        return Err(Error::Value(format!(
            "{name}: GIPL pixel size {p} is zero or not finite"
        )));
    }
    let origin = (0..n).map(|i| be_f64(b, 204 + 8 * i)).collect();
    Ok(Header {
        dims: d[..n].to_vec(),
        dtype,
        pixdim,
        origin,
    })
}

/// The LPS affine of a 2-D or 3-D header (a 2-D one gets a unit z axis), else `None`.
pub fn header_affine(h: &Header) -> Option<[[f64; 4]; 4]> {
    let n = h.dims.len();
    if n > 3 {
        return None;
    }
    let mut cols = [[0.0; 3]; 3];
    let mut origin = [0.0; 3];
    for k in 0..n {
        cols[k][k] = h.pixdim[k];
        origin[k] = h.origin[k];
    }
    if n == 2 {
        cols[2] = [0.0, 0.0, 1.0];
    }
    Some(affine(cols, origin))
}

pub struct Gipl {
    header: Header,
    compressed: bool,
    name: String,
    body: Body,
    out_shape: Vec<usize>,
}

fn read_header(file: &File, name: &str) -> Result<([u8; HEADER], bool)> {
    let mut b = [0u8; HEADER];
    let mut magic = [0u8; 2];
    file.read_exact_at(&mut magic, 0)
        .map_err(|_| Error::Value(format!("{name}: too short to be a GIPL file")))?;
    let gz = magic == [0x1f, 0x8b];
    let short = |_| {
        Error::Value(format!(
            "{name}: GIPL header is truncated (< {HEADER} bytes)"
        ))
    };
    if gz {
        let len = file.metadata()?.len();
        MultiGzDecoder::new(Span::new(file, 0, len))
            .read_exact(&mut b)
            .map_err(short)?;
    } else {
        file.read_exact_at(&mut b, 0).map_err(short)?;
    }
    Ok((b, gz))
}

/// A body error with the file's name in front, so a truncated file names itself.
fn named(name: &str, e: Error) -> Error {
    match e {
        Error::Value(m) => Error::Value(format!("{name}: {m}")),
        Error::Io(m) => Error::Io(format!("{name}: {m}")),
        e => e,
    }
}

impl Reader for Gipl {
    const FORMAT: &'static str = "gipl";

    fn open(path: &Path, sel: &Selector) -> Result<Self> {
        let sel = Pick::from_selector(sel)?;
        let name = path.display().to_string();
        let file = File::open(path)?;
        let (raw_head, compressed) = read_header(&file, &name)?;
        let header = parse(&raw_head, &name)?;
        let picked = pick(&header.dims, &sel)?;
        let out_shape = picked.out_shape.clone();
        let stored = Stored {
            start: if compressed { 0 } else { HEADER as u64 },
            encoding: if compressed {
                Encoding::Gzip
            } else {
                Encoding::Raw
            },
            packed: None,
            elem: header.dtype.size(),
            big_endian: true,
            total: element_count(&header.dims)?,
            decoded_skip: if compressed { HEADER as u64 } else { 0 },
        };
        let body = Body::open(file, stored, picked).map_err(|e| named(&name, e))?;
        Ok(Gipl {
            header,
            compressed,
            name,
            body,
            out_shape,
        })
    }

    fn layout(&self) -> Layout {
        Layout {
            dtype: self.header.dtype,
            shape: self.out_shape.clone(),
            order: Order::F,
        }
    }

    fn attrs(&self) -> Result<Attrs> {
        let h = &self.header;
        let floats = |v: &[f64]| Attr::Tuple(v.iter().map(|x| Attr::Float(*x)).collect());
        let (aff, frame, axes) = match header_affine(h) {
            Some(m) => (
                affine_attr(&m),
                Attr::Str(Frame::Lps.name().into()),
                Attr::Tuple((0..h.dims.len() as i64).map(Attr::Int).collect()),
            ),
            None => (Attr::None, Attr::None, Attr::None),
        };
        let spacing: Vec<f64> = h.pixdim.iter().map(|p| p.abs()).collect();
        Ok(vec![
            ("source_format".into(), "gipl".into()),
            ("shape_on_disk".into(), shape_attr(&h.dims)),
            ("disk_dtype".into(), h.dtype.name().into()),
            ("affine".into(), aff),
            ("affine_frame".into(), frame),
            ("affine_axes".into(), axes),
            ("spacing".into(), floats(&spacing)),
            ("origin".into(), floats(&h.origin)),
            ("compressed".into(), self.compressed.into()),
            ("scl_slope".into(), 1.0.into()),
            ("scl_inter".into(), 0.0.into()),
        ])
    }

    fn read_into(self, out: &mut [u8]) -> Result<()> {
        self.body.read_into(out).map_err(|e| named(&self.name, e))
    }
}
