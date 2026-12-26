//! Siemens mosaics: one stored picture that tiles the slices of a volume, row by row, in a square
//! grid. The tile count is the private NumberOfImagesInMosaic (0019,xx0A) or the CSA header's, the
//! slice step is the public SpacingBetweenSlices along the CSA header's SliceNormalVector, and
//! ImagePositionPatient is where a single slice as wide as the whole picture would begin, so the
//! first tile starts half the difference of the two sizes further in (nibabel, "DICOM mosaic").
//! Without a CSA2 header the slice direction is not known and the file is refused by name; so is a
//! ProtocolSliceNumber other than 0, the mark of a reversed slice order, which no file at hand
//! could confirm.

use super::dicom::{Error, Header, Samples, bad};
use super::dicom_tags::{Plane, one, private, private_u16};
use super::siemens_csa;
use dicom_dictionary_std::tags;
use dicom_object::InMemDicomObject as Obj;
use std::path::Path;

type Res<T> = Result<T, Error>;

pub struct Mosaic {
    /// Tiles along each side of the picture.
    pub grid: usize,
    pub count: usize,
    normal: [f64; 3],
    step: f64,
}

/// The mosaic layout of a file that `dicom_tags::mosaic` recognised for the reason `why`.
pub fn mosaic(obj: &Obj, why: &str, path: &Path) -> Res<Mosaic> {
    let p = path.display();
    let refuse = |what: &str| -> Error {
        Error::Value(format!("{p}: {why}; the mosaic is not unpacked: {what}"))
    };
    let csa = private(obj, 0x0029, "SIEMENS CSA HEADER", 0x10)
        .and_then(|e| e.value().to_bytes().ok())
        .ok_or_else(|| refuse("it has no CSA image header"))?;
    let csa = |name: &str| siemens_csa::numbers(&csa, name);
    let count = private(obj, 0x0019, "SIEMENS MR HEADER", 0x0A)
        .and_then(private_u16)
        .map(f64::from)
        .or_else(|| csa("NumberOfImagesInMosaic")?.first().copied())
        .filter(|&n| n >= 1.0 && n.fract() == 0.0 && n <= 65535.0)
        .ok_or_else(|| refuse("NumberOfImagesInMosaic is missing"))? as usize;
    let normal: [f64; 3] = csa("SliceNormalVector")
        .and_then(|v| v.try_into().ok())
        .filter(|n: &[f64; 3]| (n.iter().map(|x| x * x).sum::<f64>() - 1.0).abs() < 1e-3)
        .ok_or_else(|| refuse("the CSA header has no SliceNormalVector"))?;
    if csa("ProtocolSliceNumber").is_some_and(|v| v.first().is_some_and(|&n| n != 0.0)) {
        return Err(refuse("ProtocolSliceNumber says its slices are reversed"));
    }
    let step = one(obj, tags::SPACING_BETWEEN_SLICES, path)?
        .filter(|s| s.is_finite() && *s > 0.0)
        .ok_or_else(|| refuse("SpacingBetweenSlices is missing"))?;
    let mut grid = 1;
    while grid * grid < count {
        grid += 1;
    }
    Ok(Mosaic {
        grid,
        count,
        normal,
        step,
    })
}

impl Mosaic {
    /// Tile size of a `rows * cols` picture.
    pub fn tile(&self, rows: usize, cols: usize, path: &Path) -> Res<(usize, usize)> {
        if !rows.is_multiple_of(self.grid) || !cols.is_multiple_of(self.grid) {
            return bad(format!(
                "{}: a {rows} x {cols} mosaic does not divide into {n} x {n} tiles",
                path.display(),
                n = self.grid
            ));
        }
        Ok((rows / self.grid, cols / self.grid))
    }

    /// One plane per tile from the picture's own plane.
    pub fn planes(&self, top: Plane, rows: usize, cols: usize) -> Vec<Plane> {
        let first = top.ipp.zip(top.iop).zip(top.ps).map(|((p, o), ps)| {
            let hidden = |n: usize| (n * (self.grid - 1)) as f64 / 2.0;
            let (down, right) = (hidden(rows) * ps[0], hidden(cols) * ps[1]);
            std::array::from_fn::<f64, 3, _>(|k| p[k] + o[k] * right + o[k + 3] * down)
        });
        let at = |t: usize| {
            first.map(|p| std::array::from_fn(|k| p[k] + self.normal[k] * self.step * t as f64))
        };
        (0..self.count)
            .map(|t| Plane { ipp: at(t), ..top })
            .collect()
    }
}

fn gather<T: Copy>(src: &[T], h: &Header, item: usize) -> Vec<T> {
    let (rows, row) = (h.rows, h.cols * item);
    let mut out = Vec::with_capacity(h.frames * rows * row);
    for t in 0..h.frames {
        let (down, right) = (t / h.tiles, t % h.tiles);
        for r in 0..rows {
            let at = (down * rows + r) * h.tiles * row + right * row;
            out.extend_from_slice(&src[at..at + row]);
        }
    }
    out
}

/// The samples of a mosaic picture as consecutive tiles, so that frame `t` is tile `t`.
pub fn untile(s: Samples, h: &Header) -> Res<Samples> {
    let size = h.kind().0;
    Ok(match s {
        Samples::Bytes(b) => Samples::Bytes(gather(&b, h, size)),
        Samples::Words(w) => Samples::Words(gather(&w, h, 1)),
        Samples::Coded(c) => {
            let whole = Header {
                rows: h.rows * h.tiles,
                cols: h.cols * h.tiles,
                ..h.clone()
            };
            let px = Samples::Coded(c).with(&whole, 0, |f| match f {
                super::dicom_pixels::Frame::Bytes(b) => gather(b, h, size),
                super::dicom_pixels::Frame::Words(_) => Vec::new(),
            })?;
            Samples::Bytes(px)
        }
    })
}
