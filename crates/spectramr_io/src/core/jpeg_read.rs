//! JPEG decode as a `Reader`: baseline, progressive and lossless (SOF3), 8-bit grey (`(H, W)`) and
//! YCbCr/RGB (`(H, W, 3)`), uint8, as Pillow's `Image.open`; `mode="L"` is its `convert("L")`.
//! CMYK, arithmetic-coded and more than 8-bit files, lossless ones too, raise. Host-only: a file
//! decode has no device path.
//!
//! Peak memory: the file, the decoder's coefficient planes (2 bytes per sample, progressive only),
//! the decoded image and the output. `jpeg-decoder` returns the decoded image as its own `Vec`
//! (it has no decode-into API); `mode="L"` converts it in place and shrinks it, so no second
//! image is built. The output is one copy of the (selected) pixels. A declared size past
//! `MAX_BYTES` raises.
//!
//! No threads: `jpeg-decoder`'s rayon decode is off (`default-features = false`), per the
//! one-thread-per-process policy; parallelism comes from the loader's worker processes.
//!
//! Equivalence: lossless files decode exactly; the others are not bitwise. The `jpeg-decoder` IDCT and colour conversion are not libjpeg-turbo's
//! ISLOW; the measured bound against Pillow is pinned in `tests/test_jpeg.py`.

use super::dtype::DType;
use super::error::{Error, Result};
use super::png_luma::luma as luma_of;
use super::reader::Attr;
use super::reader::{Attrs, Layout, Order, Reader, no_geometry, shape_attr};
use super::select::{Dim, Selector, gather, out_shape, resolve};
use super::staged;
use jpeg_decoder::{Decoder, PixelFormat};
use std::io::Cursor;
use std::path::Path;

/// A memory guard on the decoded image, not a data limit.
const MAX_BYTES: usize = 1 << 32;

pub struct Jpeg {
    pixels: Vec<u8>,
    /// `(H, W)` or `(H, W, 3)` as stored; the decoded image is `(H, W)` when `luma`.
    disk: Vec<usize>,
    luma: bool,
    dims: Vec<Dim>,
}

fn decode_err(e: jpeg_decoder::Error) -> Error {
    match e {
        jpeg_decoder::Error::Unsupported(f) => Error::Unsupported(format!("JPEG feature {f:?}")),
        e => Error::Value(format!("JPEG does not decode: {e}")),
    }
}

impl Jpeg {
    pub fn open_file(path: &Path, sel: &Selector, luma: bool) -> Result<Self> {
        Self::open_bytes(&staged::read(path)?, sel, luma)
    }

    /// `luma`: Pillow's `convert("L")`, else as stored.
    pub fn open_bytes(data: &[u8], sel: &Selector, luma: bool) -> Result<Self> {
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
        let channels = match info.pixel_format {
            PixelFormat::L8 => 1,
            PixelFormat::RGB24 => 3,
            PixelFormat::L16 => {
                return Err(Error::Unsupported(
                    "JPEG of more than 8 bits per sample".into(),
                ));
            }
            PixelFormat::CMYK32 => return Err(Error::Unsupported("CMYK JPEG".into())),
        };
        let mut pixels = decoder.decode().map_err(decode_err)?;
        if luma && channels == 3 {
            // The write cursor trails the read cursor, so the conversion needs no second image.
            for i in 0..h * w {
                pixels[i] = luma_of(pixels[3 * i], pixels[3 * i + 1], pixels[3 * i + 2]);
            }
            pixels.truncate(h * w);
            pixels.shrink_to_fit();
        }
        let mut disk = vec![h, w];
        if channels == 3 {
            disk.push(3);
        }
        let mut jpeg = Jpeg {
            dims: Vec::new(),
            pixels,
            disk,
            luma,
        };
        jpeg.dims = resolve(&sel.items, jpeg.shape())?;
        Ok(jpeg)
    }

    fn shape(&self) -> &[usize] {
        if self.luma {
            &self.disk[..2]
        } else {
            &self.disk
        }
    }
}

impl Reader for Jpeg {
    const FORMAT: &'static str = "jpeg";

    fn open(path: &Path, sel: &Selector) -> Result<Self> {
        Self::open_file(path, sel, false)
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
        gather(&self.pixels, self.shape(), &self.dims, out);
        Ok(())
    }
}
