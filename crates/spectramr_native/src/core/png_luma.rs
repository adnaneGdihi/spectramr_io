//! PNG decoded to Pillow's mode `L`, as `Image.open(path).convert("L")` returns it: `(H, W)` uint8,
//! for every kind Pillow opens (grey 1 to 16 bit, grey+alpha, RGB, RGBA, palette; 8 or 16 bit).
//!
//! The conversion per kind is Pillow's (libImaging `Unpack.c` and `Convert.c`, Pillow 13.0):
//! - RGB, RGBA, palette: ITU-R 601-2 luma in 16-bit fixed point,
//!   `(R * 19595 + G * 38470 + B * 7471 + 0x8000) >> 16`; a palette entry through its RGB;
//! - grey+alpha: the grey sample;
//! - alpha, and tRNS on any kind, are dropped;
//! - 16-bit colour and grey+alpha: the high byte of each sample, then as 8 bit (Pillow unpacks
//!   `RGB;16B`, and `LA;16B` as RGBA, whose luma of `(v, v, v)` is `v`);
//! - 16-bit grey (`I;16`): clipped to 255, not rescaled;
//! - 1, 2 and 4-bit grey: `v * 255 / (2^d - 1)`, the decoder's expansion;
//! - a palette index past the PLTE entries reads as black (0), as Pillow pads its palette.
//!
//! Equivalence: bitwise against Pillow 13.0 on every kind above
//! (native/tests/goldens/png_strategy.npz, native/tests/test_png_luma.py). Differences: an
//! animated PNG raises (Pillow returns its default image).
//!
//! Peak memory: output + one decoded row for a non-interlaced image; output + the decoded image
//! (at most 8 bytes per pixel, RGBA16) for an Adam7 image, whose rows arrive in passes; plus one
//! `H x W` luma image when the selection is a part. 8-bit grey decodes straight into the output.
//! No threads; the row conversion is `multiversion` (AVX-512, AVX2, baseline).

use super::dtype::DType;
use super::error::{Error, Result};
use super::png_read::{decode_err, decoder};
use super::reader::{Attr, Attrs, Layout, Order, Reader, no_geometry, shape_attr};
use super::select::{Dim, Selector, gather, out_shape, resolve};
use multiversion::multiversion;
use png::{BitDepth, ColorType, Transformations};
use std::fs::File;
use std::io::BufReader;
use std::path::Path;

/// The decoder's output pixel, after palette and low-bit expansion.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Kind {
    Grey8,
    Grey16,
    GreyAlpha8,
    GreyAlpha16,
    Rgb8,
    Rgb16,
    Rgba8,
    Rgba16,
}

impl Kind {
    fn of(colour: ColorType, depth: BitDepth) -> Result<Kind> {
        let wide = depth == BitDepth::Sixteen;
        Ok(match (colour, wide) {
            (ColorType::Grayscale, false) => Kind::Grey8,
            (ColorType::Grayscale, true) => Kind::Grey16,
            (ColorType::GrayscaleAlpha, false) => Kind::GreyAlpha8,
            (ColorType::GrayscaleAlpha, true) => Kind::GreyAlpha16,
            (ColorType::Rgb, false) => Kind::Rgb8,
            (ColorType::Rgb, true) => Kind::Rgb16,
            (ColorType::Rgba, false) => Kind::Rgba8,
            (ColorType::Rgba, true) => Kind::Rgba16,
            (ColorType::Indexed, _) => {
                return Err(Error::Value("PNG palette was not expanded".into()));
            }
        })
    }

    /// Bytes per decoded pixel.
    fn size(self) -> usize {
        match self {
            Kind::Grey8 => 1,
            Kind::Grey16 | Kind::GreyAlpha8 => 2,
            Kind::Rgb8 => 3,
            Kind::GreyAlpha16 | Kind::Rgba8 => 4,
            Kind::Rgb16 => 6,
            Kind::Rgba16 => 8,
        }
    }
}

/// ITU-R 601-2 luma in Pillow's fixed point (`L24` in libImaging/Convert.c); at most 255.
#[inline(always)]
fn luma(r: u8, g: u8, b: u8) -> u8 {
    ((u32::from(r) * 19595 + u32::from(g) * 38470 + u32::from(b) * 7471 + 0x8000) >> 16) as u8
}

/// One decoded row to `L`; `dst` holds the row's pixels. 16-bit samples are big-endian.
#[multiversion(targets("x86_64+avx512f+avx512bw", "x86_64+avx2"))]
fn to_luma(kind: Kind, src: &[u8], dst: &mut [u8]) {
    let d = dst.iter_mut();
    match kind {
        Kind::Grey8 => d.zip(src).for_each(|(o, &v)| *o = v),
        Kind::Grey16 => d
            .zip(src.as_chunks::<2>().0)
            .for_each(|(o, c)| *o = u16::from_be_bytes(*c).min(255) as u8),
        Kind::GreyAlpha8 => d.zip(src.as_chunks::<2>().0).for_each(|(o, c)| *o = c[0]),
        Kind::GreyAlpha16 => d.zip(src.as_chunks::<4>().0).for_each(|(o, c)| *o = c[0]),
        Kind::Rgb8 => d
            .zip(src.as_chunks::<3>().0)
            .for_each(|(o, c)| *o = luma(c[0], c[1], c[2])),
        Kind::Rgba8 => d
            .zip(src.as_chunks::<4>().0)
            .for_each(|(o, c)| *o = luma(c[0], c[1], c[2])),
        Kind::Rgb16 => d
            .zip(src.as_chunks::<6>().0)
            .for_each(|(o, c)| *o = luma(c[0], c[2], c[4])),
        Kind::Rgba16 => d
            .zip(src.as_chunks::<8>().0)
            .for_each(|(o, c)| *o = luma(c[0], c[2], c[4])),
    }
}

pub struct PngLuma {
    reader: png::Reader<BufReader<File>>,
    kind: Kind,
    /// `(H, W)`.
    shape: Vec<usize>,
    /// The decoded image as stored: `(H, W)` or `(H, W, C)` after palette expansion.
    stored: Vec<usize>,
    wide: bool,
    interlaced: bool,
    dims: Vec<Dim>,
    /// The whole decoded image, checked against the file length at open.
    nbytes: usize,
}

impl Reader for PngLuma {
    const FORMAT: &'static str = "png";

    fn open(path: &Path, sel: &Selector) -> Result<Self> {
        let (mut decoder, bound) = decoder(path)?;
        let header = decoder.read_header_info().map_err(decode_err)?;
        let (colour, depth) = (header.color_type, header.bit_depth);
        if colour == ColorType::Indexed || (colour == ColorType::Grayscale && (depth as u8) < 8) {
            decoder.set_transformations(Transformations::EXPAND);
        }
        let reader = decoder.read_info().map_err(decode_err)?;
        let info = reader.info();
        if info.animation_control.is_some() {
            return Err(Error::Unsupported("animated PNG (APNG)".into()));
        }
        let Some(nbytes) = reader.output_buffer_size().filter(|&n| n <= bound) else {
            return Err(Error::Value(format!(
                "PNG declares a {}x{} image, more than its file can hold",
                info.width, info.height
            )));
        };
        let (out_colour, out_depth) = reader.output_color_type();
        let kind = Kind::of(out_colour, out_depth)?;
        let shape = vec![info.height as usize, info.width as usize];
        let mut stored = shape.clone();
        if out_colour.samples() > 1 {
            stored.push(out_colour.samples());
        }
        Ok(PngLuma {
            dims: resolve(&sel.items, &shape)?,
            interlaced: info.interlaced,
            reader,
            kind,
            shape,
            stored,
            wide: out_depth == BitDepth::Sixteen,
            nbytes,
        })
    }

    fn layout(&self) -> Layout {
        Layout {
            dtype: DType::U8,
            shape: out_shape(&self.dims),
            order: Order::C,
        }
    }

    fn attrs(&self) -> Result<Attrs> {
        let disk = if self.wide { ">u2" } else { "|u1" };
        let mut a: Attrs = vec![
            ("source_format".into(), "png".into()),
            ("shape_on_disk".into(), shape_attr(&self.stored)),
            ("disk_dtype".into(), Attr::Dtype(disk.into())),
        ];
        a.extend(no_geometry());
        Ok(a)
    }

    /// 8-bit grey decodes into `out` (or the luma scratch); other kinds convert row by row.
    fn read_into(mut self, out: &mut [u8]) -> Result<()> {
        let (h, w) = (self.shape[0], self.shape[1]);
        if h == 0 || w == 0 {
            return Ok(());
        }
        let whole = self
            .dims
            .iter()
            .zip(&self.shape)
            .all(|(d, &n)| d.is_full(n));
        let mut scratch = Vec::new();
        let dest: &mut [u8] = if whole {
            &mut *out
        } else {
            scratch.resize(h * w, 0);
            &mut scratch
        };
        let line = w
            .checked_mul(self.kind.size())
            .filter(|&n| n.checked_mul(h) == Some(self.nbytes))
            .ok_or_else(|| Error::Value("PNG row size disagrees with its image size".into()))?;
        if self.kind == Kind::Grey8 {
            self.reader.next_frame(dest).map_err(decode_err)?;
        } else if self.interlaced {
            let mut image = vec![0u8; self.nbytes];
            self.reader.next_frame(&mut image).map_err(decode_err)?;
            for (src, dst) in image.chunks_exact(line).zip(dest.chunks_exact_mut(w)) {
                to_luma(self.kind, src, dst);
            }
        } else {
            let mut row = vec![0u8; line];
            for dst in dest.chunks_exact_mut(w) {
                if self
                    .reader
                    .read_row(&mut row)
                    .map_err(decode_err)?
                    .is_none()
                {
                    return Err(Error::Value("PNG ends before its last row".into()));
                }
                to_luma(self.kind, &row, dst);
            }
        }
        if !whole {
            gather(&scratch, &self.shape, &self.dims, out);
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::{Kind, luma, to_luma};

    #[test]
    fn luma_spans_0_to_255_and_weights_green_most() {
        assert_eq!(luma(0, 0, 0), 0);
        assert_eq!(luma(255, 255, 255), 255);
        assert_eq!(
            (luma(255, 0, 0), luma(0, 255, 0), luma(0, 0, 255)),
            (76, 150, 29)
        );
        for v in 0..=255u8 {
            assert_eq!(luma(v, v, v), v);
        }
    }

    #[test]
    fn sixteen_bit_grey_clips_and_colour_takes_the_high_byte() {
        let mut out = [0u8; 3];
        to_luma(Kind::Grey16, &[0, 7, 0, 255, 1, 0], &mut out);
        assert_eq!(out, [7, 255, 255]);
        let mut one = [0u8; 1];
        to_luma(Kind::Rgb16, &[255, 0, 255, 1, 255, 2], &mut one);
        assert_eq!(one, [255]);
        to_luma(Kind::GreyAlpha16, &[9, 200, 0, 0], &mut one);
        assert_eq!(one, [9]);
    }
}
