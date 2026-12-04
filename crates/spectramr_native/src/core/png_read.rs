//! PNG decode as a `Reader`: 8/16-bit grey, grey+alpha, RGB and RGBA as stored, and palette
//! images expanded to RGB (RGBA when the palette has transparency), as Pillow's
//! `convert("RGB"/"RGBA")`. Output `(H, W)` or `(H, W, C)`, uint8 or native-endian uint16.
//! Grey below 8 bits, transparency on a non-palette image and animation raise.
//!
//! Peak memory: whole image = output (decoded straight into it) + the decoder's row buffers;
//! a selection = output + one decoded image (PNG has no random access). The decoded size is
//! checked against the file length (DEFLATE's 1032:1 bound) before anything is allocated.
//! No threads; decode is the `png` crate's, the 16-bit swap `multiversion` SIMD.
//!
//! Equivalence: bitwise against the encoded array and against Pillow's decode
//! (native/tests/test_png.py). Differences from Pillow, each pinned:
//! - palette images come back expanded (Pillow returns indices; `convert` matches);
//! - 16-bit images come back uint16 (Pillow's mode depends on its version);
//! - tRNS on a non-palette image, grey below 8 bits and APNG raise (`test_planted_violations_raise`).

use super::convert::swap_in_place;
use super::dtype::DType;
use super::error::{Error, Result};
use super::limits::inflate_bound;
use super::reader::{Attr, Attrs, Layout, Order, Reader, shape_attr};
use super::select::{Dim, Selector, gather, out_shape, resolve};
use png::{BitDepth, ColorType, Decoder, Transformations};
use std::fs::File;
use std::io::BufReader;
use std::path::Path;

pub struct Png {
    reader: png::Reader<BufReader<File>>,
    shape: Vec<usize>,
    dtype: DType,
    dims: Vec<Dim>,
    /// The whole decoded image, checked against the file length at open.
    nbytes: usize,
}

fn decode_err(e: png::DecodingError) -> Error {
    match e {
        png::DecodingError::IoError(e) if e.kind() != std::io::ErrorKind::UnexpectedEof => e.into(),
        e => Error::Value(format!("PNG does not decode: {e}")),
    }
}

impl Reader for Png {
    const FORMAT: &'static str = "png";

    fn open(path: &Path, sel: &Selector) -> Result<Self> {
        let file = File::open(path)?;
        // DEFLATE expands at most 1032:1, so no image decodes past this from a file this long;
        // the decoder's own allocation limit is set to it instead of its fixed 64 MiB default.
        let bound = usize::try_from(inflate_bound(file.metadata()?.len())).unwrap_or(usize::MAX);
        let limits = png::Limits {
            bytes: bound.max(1 << 20),
        };
        let mut decoder = Decoder::new_with_limits(BufReader::new(file), limits);
        let header = decoder.read_header_info().map_err(decode_err)?;
        let (colour, depth) = (header.color_type, header.bit_depth);
        if colour == ColorType::Grayscale && (depth as u8) < 8 {
            return Err(Error::Unsupported(format!(
                "{}-bit greyscale (bit depths below 8)",
                depth as u8
            )));
        }
        if colour == ColorType::Indexed {
            decoder.set_transformations(Transformations::EXPAND);
        }
        let reader = decoder.read_info().map_err(decode_err)?;
        let info = reader.info();
        if info.animation_control.is_some() {
            return Err(Error::Unsupported("animated PNG (APNG)".into()));
        }
        if colour != ColorType::Indexed && info.trns.is_some() {
            return Err(Error::Unsupported(format!(
                "tRNS transparency on a {colour:?} image"
            )));
        }
        let need = reader.output_buffer_size().filter(|&n| n <= bound);
        let Some(nbytes) = need else {
            return Err(Error::Value(format!(
                "PNG declares a {}x{} image, more than its file can hold",
                info.width, info.height
            )));
        };
        let (out_colour, out_depth) = reader.output_color_type();
        let channels = out_colour.samples();
        let mut shape = vec![info.height as usize, info.width as usize];
        if channels > 1 {
            shape.push(channels);
        }
        let dtype = if out_depth == BitDepth::Sixteen {
            DType::U16
        } else {
            DType::U8
        };
        Ok(Png {
            dims: resolve(&sel.items, &shape)?,
            reader,
            shape,
            dtype,
            nbytes,
        })
    }

    fn layout(&self) -> Layout {
        Layout {
            dtype: self.dtype,
            shape: out_shape(&self.dims),
            order: Order::C,
        }
    }

    fn attrs(&self) -> Result<Attrs> {
        let disk = if self.dtype == DType::U16 {
            ">u2"
        } else {
            "|u1"
        };
        Ok(vec![
            ("source_format".into(), "png".into()),
            ("shape_on_disk".into(), shape_attr(&self.shape)),
            ("disk_dtype".into(), Attr::Dtype(disk.into())),
            ("affine".into(), Attr::None),
            ("spacing".into(), Attr::None),
            ("scl_slope".into(), 1.0.into()),
            ("scl_inter".into(), 0.0.into()),
            ("scaling_applied".into(), false.into()),
        ])
    }

    /// Decodes into `out` directly for the whole image, else into a scratch image and gathers.
    fn read_into(mut self, out: &mut [u8]) -> Result<()> {
        let whole = self
            .dims
            .iter()
            .zip(&self.shape)
            .all(|(d, &n)| d.is_full(n));
        let size = self.dtype.size();
        let mut scratch = Vec::new();
        let image: &mut [u8] = if whole {
            &mut *out
        } else {
            scratch.resize(self.nbytes, 0);
            &mut scratch
        };
        self.reader.next_frame(image).map_err(decode_err)?;
        if size == 2 && cfg!(target_endian = "little") {
            swap_in_place(image, 2);
        }
        if !whole {
            let (src, dst) = (scratch.as_slice(), out);
            match size {
                2 => gather(
                    src.as_chunks::<2>().0,
                    &self.shape,
                    &self.dims,
                    dst.as_chunks_mut::<2>().0,
                ),
                _ => gather(src, &self.shape, &self.dims, dst),
            }
        }
        Ok(())
    }
}
