//! JPEG decode as a `Reader`: baseline and progressive, 8-bit grey (`(H, W)`) and YCbCr/RGB
//! (`(H, W, 3)`), uint8, as Pillow's `Image.open`; `mode="L"` is its `convert("L")`. CMYK, 12-bit,
//! lossless and arithmetic-coded files raise. Host-only: a file decode has no device path.
//!
//! Peak memory: the file + the decoder's coefficient planes (2 bytes per sample, progressive only)
//! + the output; a selection adds one decoded image. A declared size past `MAX_BYTES` raises.
//!
//! Equivalence: not bitwise. The `jpeg-decoder` IDCT and colour conversion are not libjpeg-turbo's
//! ISLOW; the measured bound against Pillow is pinned in `tests/test_jpeg.py`.

use super::dtype::DType;
use super::error::{Error, Result};
use super::png_luma::luma;
use super::reader::Attr;
use super::reader::{Attrs, Layout, Order, Reader, no_geometry, shape_attr};
use super::select::{Dim, Selector, gather, out_shape, resolve};
use jpeg_decoder::{Decoder, PixelFormat};
use std::io::Cursor;
use std::path::Path;

/// A memory guard on the decoded image, not a data limit.
const MAX_BYTES: usize = 1 << 32;

/// `convert("L")` or as stored.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mode {
    Stored,
    L,
}

pub struct Jpeg {
    pixels: Vec<u8>,
    shape: Vec<usize>,
    /// `(H, W)` or `(H, W, 3)` as stored.
    disk: Vec<usize>,
    dims: Vec<Dim>,
}

fn decode_err(e: jpeg_decoder::Error) -> Error {
    match e {
        jpeg_decoder::Error::Unsupported(f) => Error::Unsupported(format!("JPEG feature {f:?}")),
        e => Error::Value(format!("JPEG does not decode: {e}")),
    }
}

impl Jpeg {
    pub fn open_file(path: &Path, sel: &Selector, mode: Mode) -> Result<Self> {
        Self::open_bytes(&std::fs::read(path)?, sel, mode)
    }

    pub fn open_bytes(data: &[u8], sel: &Selector, mode: Mode) -> Result<Self> {
        let mut decoder = Decoder::new(Cursor::new(data));
        decoder.read_info().map_err(decode_err)?;
        let info = decoder
            .info()
            .ok_or_else(|| Error::Value("JPEG has no frame header".into()))?;
        let (h, w) = (usize::from(info.height), usize::from(info.width));
        if h.saturating_mul(w).saturating_mul(3) > MAX_BYTES {
            return Err(Error::Value(format!(
                "JPEG declares a {w}x{h} image, past the {MAX_BYTES}-byte guard"
            )));
        }
        let format = info.pixel_format;
        let mut pixels = decoder.decode().map_err(decode_err)?;
        let channels = match format {
            PixelFormat::L8 => 1,
            PixelFormat::RGB24 => 3,
            PixelFormat::L16 => return Err(Error::Unsupported("12-bit JPEG".into())),
            PixelFormat::CMYK32 => return Err(Error::Unsupported("CMYK JPEG".into())),
        };
        if mode == Mode::L && channels == 3 {
            pixels = pixels
                .chunks_exact(3)
                .map(|p| luma(p[0], p[1], p[2]))
                .collect();
        }
        let mut disk = vec![h, w];
        if channels == 3 {
            disk.push(3);
        }
        let shape = if mode == Mode::L {
            vec![h, w]
        } else {
            disk.clone()
        };
        Ok(Jpeg {
            dims: resolve(&sel.items, &shape)?,
            pixels,
            shape,
            disk,
        })
    }
}

impl Reader for Jpeg {
    const FORMAT: &'static str = "jpeg";

    fn open(path: &Path, sel: &Selector) -> Result<Self> {
        Self::open_file(path, sel, Mode::Stored)
    }

    fn layout(&self) -> Layout {
        Layout {
            dtype: DType::U8,
            shape: out_shape(&self.dims),
            order: Order::C,
        }
    }

    fn attrs(&self) -> Result<Attrs> {
        let mut a: Attrs = vec![
            ("source_format".into(), "jpeg".into()),
            ("shape_on_disk".into(), shape_attr(&self.disk)),
            ("disk_dtype".into(), Attr::Dtype("|u1".into())),
        ];
        a.extend(no_geometry());
        Ok(a)
    }

    fn read_into(self, out: &mut [u8]) -> Result<()> {
        gather(&self.pixels, &self.shape, &self.dims, out);
        Ok(())
    }
}
