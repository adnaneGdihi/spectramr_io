//! MetaImage (`.mha` single file, `.mhd` + raw or `.zraw` pair) as a `Reader`: the whole volume
//! or a NumPy basic index of it, in file axis order (`DimSize`, x first) and Fortran layout, so
//! the stored bytes are the array with no transpose. Element byte order is converted to native.
//!
//! The affine (`affine_frame` = LPS) has index-axis `k` along `TransformMatrix` row `k` times
//! `ElementSpacing[k]`, and the origin is `Offset` (`Position` is accepted as its synonym). It is
//! given for 2-D and 3-D volumes; a 2-D volume gets a unit z axis, as ITK does. Other dimensions
//! return `affine = None`. `CenterOfRotation` and `AnatomicalOrientation` are reported as
//! attributes only: neither changes the affine ITK reads.
//!
//! Peak memory: the output plus the body's streaming window (see `body.rs`). Equivalence: bit for
//! bit with SimpleITK 2.5.8 on the data and within 1e-9 on the affine (`native/tests`).

use super::body::{Body, Encoding, Stored, sibling_path};
use super::error::{Error, Result};
use super::geometry::{Frame, affine, affine_attr};
use super::metaimage_header::{DataFile, Header, parse};
use super::reader::{Attr, Attrs, Layout, Order, Reader, shape_attr};
use super::select::Selector;
use super::volume_gather::{Pick, pick};
use super::volume_select::element_count;
use std::fs::File;
use std::io::BufReader;
use std::path::Path;

pub struct MetaImage {
    header: Header,
    body: Body,
    out_shape: Vec<usize>,
}

/// The LPS affine of a 2-D or 3-D header, or `None` for any other dimension.
pub fn header_affine(h: &Header) -> Option<[[f64; 4]; 4]> {
    let n = h.dims.len();
    if n != 2 && n != 3 {
        return None;
    }
    let mut cols = [[0.0, 0.0, 0.0]; 3];
    let mut origin = [0.0; 3];
    for k in 0..n {
        let s = h.spacing[k];
        for i in 0..n {
            cols[k][i] = h.transform[k * n + i] * s;
        }
        origin[k] = h.offset[k];
    }
    if n == 2 {
        cols[2] = [0.0, 0.0, 1.0];
    }
    Some(affine(cols, origin))
}

impl Reader for MetaImage {
    const FORMAT: &'static str = "metaimage";

    fn open(path: &Path, sel: &Selector) -> Result<Self> {
        let sel = Pick::from_selector(sel)?;
        let file = File::open(path)?;
        let header = {
            let mut rd = BufReader::new(&file);
            parse(&mut rd)?
        };
        let (data, start) = match &header.data {
            DataFile::Local => (file, header.header_len),
            DataFile::External(name) => {
                let f = File::open(sibling_path(path, name)?)?;
                let start = match header.header_size.unwrap_or(0) {
                    -1 => {
                        let raw = element_count(&header.dims)?
                            .checked_mul(header.dtype.size())
                            .and_then(|b| u64::try_from(b).ok())
                            .ok_or_else(|| {
                                Error::Value(format!("shape {:?} overflows", header.dims))
                            })?;
                        f.metadata()?.len().checked_sub(raw).ok_or_else(|| {
                            Error::Value("the data file is shorter than its declared data".into())
                        })?
                    }
                    n => u64::try_from(n)
                        .map_err(|_| Error::Value(format!("HeaderSize {n} is negative")))?,
                };
                (f, start)
            }
        };
        let picked = pick(&header.dims, &sel)?;
        let out_shape = picked.out_shape.clone();
        let stored = Stored {
            start,
            encoding: header.encoding,
            packed: header.packed,
            elem: header.dtype.size(),
            big_endian: header.big_endian,
            total: element_count(&header.dims)?,
            decoded_skip: 0,
        };
        let body = Body::open(data, stored, picked)?;
        Ok(MetaImage {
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
        let floats = |v: &[f64]| Attr::Tuple(v.iter().map(|x| Attr::Float(*x)).collect());
        let (aff, name, axes) = match header_affine(h) {
            Some(m) => {
                let n = h.dims.len().min(3) as i64;
                let axes = Attr::Tuple((0..n).map(Attr::Int).collect());
                (affine_attr(&m), Attr::Str(Frame::Lps.name().into()), axes)
            }
            None => (Attr::None, Attr::None, Attr::None),
        };
        Ok(vec![
            ("source_format".into(), "metaimage".into()),
            ("shape_on_disk".into(), shape_attr(&h.dims)),
            ("disk_dtype".into(), h.dtype.name().into()),
            ("affine".into(), aff),
            ("affine_frame".into(), name),
            ("affine_axes".into(), axes),
            ("spacing".into(), floats(&h.spacing)),
            ("origin".into(), floats(&h.offset)),
            ("center_of_rotation".into(), floats(&h.center)),
            (
                "anatomical_orientation".into(),
                h.orientation.as_deref().into(),
            ),
            ("compressed".into(), (h.encoding != Encoding::Raw).into()),
            ("scl_slope".into(), 1.0.into()),
            ("scl_inter".into(), 0.0.into()),
        ])
    }

    fn read_into(self, out: &mut [u8]) -> Result<()> {
        self.body.read_into(out)
    }
}
