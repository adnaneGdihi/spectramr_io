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
use super::reader::{Attr, Attrs, Layout, Order, Reader, no_geometry, shape_attr};
use super::select::{Dim, Selector, gather, out_shape, resolve};
use super::staged;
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

pub(super) fn decode_err(e: png::DecodingError) -> Error {
    match e {
        png::DecodingError::IoError(e) if e.kind() != std::io::ErrorKind::UnexpectedEof => e.into(),
        e => Error::Value(format!("PNG does not decode: {e}")),
    }
}

/// A decoder whose allocation limit is `bound`, the most a file this long can decode to:
/// DEFLATE expands at most 1032:1, so this replaces the decoder's fixed 64 MiB default.
pub(super) fn decoder(path: &Path) -> Result<(Decoder<BufReader<File>>, usize)> {
    let file = staged::open(path)?;
    let bound = usize::try_from(inflate_bound(file.metadata()?.len())).unwrap_or(usize::MAX);
    let limits = png::Limits {
        bytes: bound.max(1 << 20),
    };
    Ok((
        Decoder::new_with_limits(BufReader::new(file), limits),
        bound,
    ))
}

pub(super) fn refuse_apng(info: &png::Info<'_>) -> Result<()> {
    if info.animation_control.is_some() {
        return Err(Error::Unsupported("animated PNG (APNG)".into()));
    }
    Ok(())
}

/// The decoded size of the image, refused when a file as long as this one cannot hold it.
pub(super) fn decoded_size(reader: &png::Reader<BufReader<File>>, bound: usize) -> Result<usize> {
    reader
        .output_buffer_size()
        .filter(|&n| n <= bound)
        .ok_or_else(|| {
            let info = reader.info();
            Error::Value(format!(
                "PNG declares a {}x{} image, more than its file can hold",
                info.width, info.height
            ))
        })
}

/// The attrs of both readers: `shape` as stored on disk, 16-bit samples big-endian.
pub(super) fn attrs_of(shape: &[usize], wide: bool) -> Result<Attrs> {
    let disk = if wide { ">u2" } else { "|u1" };
    let mut a: Attrs = vec![
        ("source_format".into(), "png".into()),
        ("shape_on_disk".into(), shape_attr(shape)),
        ("disk_dtype".into(), Attr::Dtype(disk.into())),
    ];
    a.extend(no_geometry());
    Ok(a)
}

impl Reader for Png {
    const FORMAT: &'static str = "png";

    fn open(path: &Path, sel: &Selector) -> Result<Self> {
        let (mut decoder, bound) = decoder(path)?;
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
        refuse_apng(info)?;
        if colour != ColorType::Indexed && info.trns.is_some() {
            return Err(Error::Unsupported(format!(
                "tRNS transparency on a {colour:?} image"
            )));
        }
        let nbytes = decoded_size(&reader, bound)?;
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
        attrs_of(&self.shape, self.dtype == DType::U16)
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
        let swap = size == 2 && cfg!(target_endian = "little");
        if whole {
            if swap {
                swap_in_place(out, 2);
            }
            return Ok(());
        }
        match size {
            2 => gather(
                scratch.as_chunks::<2>().0,
                &self.shape,
                &self.dims,
                out.as_chunks_mut::<2>().0,
            ),
            _ => gather(&scratch, &self.shape, &self.dims, out),
        }
        // The gather moves whole words, so the selection is swapped instead of the image.
        if swap {
            swap_in_place(out, 2);
        }
        Ok(())
    }
}
