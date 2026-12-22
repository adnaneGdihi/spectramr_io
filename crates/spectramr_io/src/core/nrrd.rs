//! NRRD (inline or detached `data file`, encodings raw and gzip) as a `Reader`: the whole volume
//! or a NumPy basic index of it, in file axis order (`sizes`, x first) and Fortran layout, so the
//! stored bytes are the array with no transpose. Byte order is converted to native.
//!
//! The affine is in the frame the file declares and is not converted: `left-posterior-superior`
//! (LPS) or `right-anterior-superior` (RAS), reported as `affine_frame`. Its columns are the
//! `space directions` of the spatial axes (the axes with a direction, not `none`), which carry the
//! spacing, and its origin is `space origin`. The affine exists for two or three spatial axes
//! whose vectors match their count; a missing `space` or `space origin` gives `None` or a zero
//! origin, reported by `origin_declared`. Absent geometry is never guessed.
//!
//! Peak memory: the output plus the body's streaming window (see `body.rs`). Equivalence: bit for
//! bit with SimpleITK 2.5.8 and pynrrd on the data, and the affine within 1e-9 (`native/tests`).

use super::body::{Body, Encoding, Stored, sibling_path};
use super::error::{Error, Result};
use super::geometry::{Affine, affine, affine_attr};
use super::nrrd_header::{DataFile, Header, parse};
use super::reader::{Attr, Attrs, Layout, Order, Reader, shape_attr};
use super::select::Selector;
use super::volume_gather::{Pick, pick};
use super::volume_select::element_count;
use std::fs::File;
use std::io::BufReader;
use std::os::unix::fs::FileExt;
use std::path::Path;

pub struct Nrrd {
    header: Header,
    body: Body,
    out_shape: Vec<usize>,
}

/// The affine and the array axes it describes, or `None` when the geometry is absent.
pub fn header_affine(h: &Header) -> Option<(Affine, Vec<usize>)> {
    h.space?;
    let dirs = h.directions.as_ref()?;
    let axes: Vec<usize> = dirs
        .iter()
        .enumerate()
        .filter(|(_, d)| d.is_some())
        .map(|(i, _)| i)
        .collect();
    if axes.len() != 2 && axes.len() != 3 {
        return None;
    }
    let mut cols = [[0.0; 3]; 3];
    for (k, &ax) in axes.iter().enumerate() {
        let v = dirs[ax].as_ref()?;
        if v.len() != axes.len() {
            return None;
        }
        cols[k][..v.len()].copy_from_slice(v);
    }
    if axes.len() == 2 {
        cols[2] = [0.0, 0.0, 1.0];
    }
    let mut origin = [0.0; 3];
    if let Some(o) = &h.origin {
        if o.len() != axes.len() {
            return None;
        }
        origin[..o.len()].copy_from_slice(o);
    }
    Some((affine(cols, origin), axes))
}

/// Byte offset of the stored data: `line skip` lines after `base`, then `byte skip` bytes for a
/// raw body. A `byte skip` of -1 places a raw body as the last `raw` bytes of the file.
fn data_start(file: &File, base: u64, h: &Header, raw: u64) -> Result<u64> {
    if h.byte_skip == -1 {
        if h.line_skip != 0 || h.encoding != Encoding::Raw {
            return Err(Error::Unsupported(
                "byte skip -1 with a line skip or a compressed encoding is not read".into(),
            ));
        }
        return file
            .metadata()?
            .len()
            .checked_sub(raw)
            .ok_or_else(|| Error::Value("the file is shorter than its declared data".into()));
    }
    let at = skip_lines(file, base, h.line_skip)?;
    // A compressed body's byte skip is applied after decoding (see `Stored::decoded_skip`).
    Ok(if h.encoding == Encoding::Raw {
        at + h.byte_skip as u64
    } else {
        at
    })
}

/// The offset just past the `n`th newline at or after `from`, reading 4 KiB at a time.
fn skip_lines(file: &File, from: u64, n: u64) -> Result<u64> {
    let (mut at, mut left) = (from, n);
    let mut buf = [0u8; 4096];
    while left > 0 {
        let got = file.read_at(&mut buf, at)?;
        if got == 0 {
            return Err(Error::Value(
                "the file ends before the declared line skip".into(),
            ));
        }
        for (i, b) in buf[..got].iter().enumerate() {
            if *b == b'\n' {
                left -= 1;
                if left == 0 {
                    return Ok(at + i as u64 + 1);
                }
            }
        }
        at += got as u64;
    }
    Ok(at)
}

impl Reader for Nrrd {
    const FORMAT: &'static str = "nrrd";

    fn open(path: &Path, sel: &Selector) -> Result<Self> {
        let sel = Pick::from_selector(sel)?;
        let file = File::open(path)?;
        let header = {
            let mut rd = BufReader::new(&file);
            parse(&mut rd)?
        };
        let total = element_count(&header.dims)?;
        let elem = header.dtype.size();
        let raw = (total as u64)
            .checked_mul(elem as u64)
            .ok_or_else(|| Error::Value("data size overflows".into()))?;
        let (data, base) = match &header.data {
            DataFile::Inline => (file, header.header_len),
            DataFile::Detached(name) => (File::open(sibling_path(path, name)?)?, 0),
        };
        let start = data_start(&data, base, &header, raw)?;
        let picked = pick(&header.dims, &sel)?;
        let out_shape = picked.out_shape.clone();
        let stored = Stored {
            start,
            encoding: header.encoding,
            packed: None,
            elem,
            big_endian: header.big_endian,
            total,
            decoded_skip: if header.encoding == Encoding::Raw {
                0
            } else {
                header.byte_skip.max(0) as u64
            },
        };
        let body = Body::open(data, stored, picked)?;
        Ok(Nrrd {
            header,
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
        let (aff, frame, axes) = match (header_affine(h), h.space) {
            (Some((m, axes)), Some(f)) => (
                affine_attr(&m),
                Attr::Str(f.name().into()),
                Attr::Tuple(axes.iter().map(|&a| Attr::Int(a as i64)).collect()),
            ),
            _ => (Attr::None, Attr::None, Attr::None),
        };
        let spacing = match &h.directions {
            Some(d) => Attr::Tuple(
                d.iter()
                    .map(|v| match v {
                        Some(v) => Attr::Float(v.iter().map(|x| x * x).sum::<f64>().sqrt()),
                        None => Attr::None,
                    })
                    .collect(),
            ),
            None => Attr::None,
        };
        let origin = match &h.origin {
            Some(o) => Attr::Tuple(o.iter().map(|x| Attr::Float(*x)).collect()),
            None => Attr::None,
        };
        Ok(vec![
            ("source_format".into(), "nrrd".into()),
            ("nrrd_version".into(), Attr::Int(h.version as i64)),
            ("shape_on_disk".into(), shape_attr(&h.dims)),
            ("disk_dtype".into(), h.dtype.name().into()),
            (
                "encoding".into(),
                match h.encoding {
                    Encoding::Gzip => "gzip",
                    _ => "raw",
                }
                .into(),
            ),
            ("affine".into(), aff),
            ("affine_frame".into(), frame),
            ("affine_axes".into(), axes),
            ("spacing".into(), spacing),
            ("origin".into(), origin),
            ("origin_declared".into(), h.origin.is_some().into()),
            ("scl_slope".into(), 1.0.into()),
            ("scl_inter".into(), 0.0.into()),
        ])
    }

    fn read_into(self, out: &mut [u8]) -> Result<()> {
        self.body.read_into(out)
    }
}
