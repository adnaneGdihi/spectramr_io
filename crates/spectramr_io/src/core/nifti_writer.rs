//! Single-file NIfTI-1 as nibabel 5 writes `Nifti1Image(array, affine)` (`nib.save`,
//! `WriterService.write_volume`), and the `encodings.write_nifti` recipe (qform code 1, sform
//! code 0, the vector intent). The header uses the reader's layout (`nifti::NIFTI1`, `MAGIC1`,
//! `code_of`); voxels go out in Fortran order through `strided::View` (byte-swapped when the
//! input is big-endian, as nibabel stores native little-endian); `.nii.gz` streams the same
//! bytes through `gzip_writer::Members`.
//!
//! Fields written: dim, datatype, bitpix, pixdim (qfac, the affine's column norms, then the
//! caller's zooms), vox_offset 352, scl_slope 1, scl_inter 0, xyzt_units, the sform from the
//! affine (code 2) and the qform from `nifti_qform` (code 0), magic `n+1`, four zero extension
//! bytes; every other field is zero. Refused as nibabel refuses: bool and float16 (no NIfTI
//! code), int64/uint64 (nibabel asks for an explicit dtype), more than 7 axes, an axis over
//! 32767, zooms of the wrong count or negative. Refused where nibabel writes something odd: a
//! temporal unit given as the spatial one, and FreeSurfer's (N > 32767, 1, 1) shape hacks.
//!
//! `pair_header`/`write_pair` write nibabel's `Nifti1Pair`: a 348-byte `.hdr` (magic `ni1`,
//! vox_offset 0) and an `.img` of the voxels.
//!
//! Peak memory: the 352-byte header + one gather chunk (`publish::BUF`); with gzip, plus
//! `threads` blocks of `gzip_writer::MIN_BLOCK` in and out.

use super::convert::swap_in_place;
use super::dtype::DType;
use super::error::{Error, Result};
use super::names::{List, Names};
use super::nifti::{MAGIC1, NIFTI1, code_of, parse_header};
use super::nifti_qform::{Affine, qform};
use super::publish::{BUF, put, write_err};
use super::strided::View;
use std::io::Write;

pub const HEADER_LEN: usize = 352;
pub const PAIR_HEADER_LEN: usize = 348;
const VOX_OFFSET: f32 = 352.0;
const INTENT_VECTOR: i16 = 1007;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Recipe {
    /// `Nifti1Image(array, affine)`: sform code 2 (aligned), qform code 0.
    Image,
    /// `encodings.write_nifti`: qform code 1 (scanner), sform code 0, the vector intent when
    /// `vector`. A sheared affine the qform cannot hold falls back to `Image` on save, as
    /// nibabel's `update_header` does.
    Scanner { vector: bool },
}

pub struct Spec<'a> {
    pub dtype: DType,
    pub shape: &'a [usize],
    pub affine: &'a Affine,
    pub zooms: Option<&'a [f64]>,
    pub units: Option<&'a str>,
    pub recipe: Recipe,
}

fn refused(dtype: DType) -> Error {
    match dtype {
        DType::I64 | DType::U64 => Error::Value(format!(
            "Image data has type {}, which may cause incompatibilities with other tools. \
             To use this type, pass an explicit header or dtype argument to Nifti1Image().",
            dtype.name()
        )),
        d => Error::Type(format!("data dtype \"{}\" not supported", d.name())),
    }
}

const XYZ_UNITS: Names<u8> = Names::pairs(
    &[("unknown", 0), ("meter", 1), ("mm", 2), ("micron", 3)],
    "spatial unit {name:?} is not one of {legal}",
    List::Plain,
);

fn xyz_code(units: Option<&str>) -> Result<u8> {
    Ok(XYZ_UNITS.parse(units.unwrap_or("unknown"))?)
}

fn set<const N: usize>(h: &mut [u8], at: usize, v: [u8; N]) {
    h[at..at + N].copy_from_slice(&v);
}

/// The 352 header bytes (348 + the four-byte extension flag).
pub fn header(s: &Spec) -> Result<[u8; HEADER_LEN]> {
    let code = match s.dtype {
        DType::I64 | DType::U64 => None,
        d => code_of(d),
    }
    .ok_or_else(|| refused(s.dtype))?;
    let nd = s.shape.len();
    if nd > 7 {
        return Err(Error::Value(format!(
            "shape {:?} has more than 7 axes",
            s.shape
        )));
    }
    if let Some(&n) = s.shape.iter().find(|&&n| n > i16::MAX as usize) {
        return Err(Error::Value(format!(
            "shape {:?}: axis length {n} does not fit in the NIfTI-1 dim field",
            s.shape
        )));
    }
    let [
        dim,
        datatype,
        pixdim,
        vox,
        slope,
        _,
        qcode,
        scode,
        quat,
        qoff,
        srow,
    ] = NIFTI1.at;
    let [intent_code, _, _, _, xyzt, _] = NIFTI1.misc;
    let mut h = [0u8; HEADER_LEN];
    set(&mut h, 0, 348i32.to_le_bytes());
    for k in 0..8 {
        let v = match k {
            0 => nd as i16,
            k if k <= nd => s.shape[k - 1] as i16,
            _ => 1,
        };
        set(&mut h, dim + 2 * k, v.to_le_bytes());
    }
    set(&mut h, datatype, code.to_le_bytes());
    // bitpix follows datatype in both NIfTI versions.
    set(
        &mut h,
        datatype + 2,
        ((s.dtype.size() * 8) as i16).to_le_bytes(),
    );
    let q = qform(s.affine)?;
    let mut pix = [1.0f64; 8];
    pix[0] = q.qfac;
    pix[1..4].copy_from_slice(&q.zooms);
    if nd == 0 {
        // nibabel reads dim[0] = 0 back as shape (0,), so `update_header` re-sets the shape,
        // which resets pixdim[1:] to 1.
        pix[1..].fill(1.0);
    }
    if let Some(z) = s.zooms {
        if z.len() != nd {
            return Err(Error::Value(format!(
                "Expecting {nd} zoom values for ndim {nd}"
            )));
        }
        if z.iter().any(|&v| v < 0.0) {
            return Err(Error::Value("zooms must be positive".into()));
        }
        pix[1..=nd].copy_from_slice(z);
    }
    for (k, p) in pix.iter().enumerate() {
        set(&mut h, pixdim + 4 * k, (*p as f32).to_le_bytes());
    }
    set(&mut h, vox, VOX_OFFSET.to_le_bytes());
    set(&mut h, slope, 1.0f32.to_le_bytes());
    h[xyzt] = xyz_code(s.units)?;
    for k in 0..3 {
        set(&mut h, quat + 4 * k, (q.bcd[k] as f32).to_le_bytes());
        set(&mut h, qoff + 4 * k, (q.offset[k] as f32).to_le_bytes());
        for (c, v) in s.affine[k].iter().enumerate() {
            set(&mut h, srow + 16 * k + 4 * c, (*v as f32).to_le_bytes());
        }
    }
    h[MAGIC1..MAGIC1 + 4].copy_from_slice(b"n+1\0");
    let (q_code, s_code) = match s.recipe {
        Recipe::Image => (0i16, 2i16),
        Recipe::Scanner { vector } => {
            if vector {
                set(&mut h, intent_code, INTENT_VECTOR.to_le_bytes());
            }
            (1, 0)
        }
    };
    set(&mut h, qcode, q_code.to_le_bytes());
    set(&mut h, scode, s_code.to_le_bytes());
    if s_code == 0 && !allclose(s.affine, &parse_header(&h)?.affine()?) {
        set(&mut h, qcode, 0i16.to_le_bytes());
        set(&mut h, scode, 2i16.to_le_bytes());
    }
    Ok(h)
}

/// `np.allclose(a, b)`: `|a - b| <= 1e-8 + 1e-5 * |b|` everywhere.
pub fn allclose(a: &Affine, b: &Affine) -> bool {
    a.iter()
        .flatten()
        .zip(b.iter().flatten())
        .all(|(x, y)| (x - y).abs() <= 1e-8 + 1e-5 * y.abs())
}

fn check_view(view: &View, s: &Spec) -> Result<()> {
    if view.shape() != s.shape || view.item() != s.dtype.size() {
        return Err(Error::Value(format!(
            "spec {:?} {} does not describe the view {:?} of {}-byte items",
            s.shape,
            s.dtype.name(),
            view.shape(),
            view.item()
        )));
    }
    Ok(())
}

/// The voxels in Fortran order; `big` says the view's elements are big-endian.
fn voxels(out: &mut impl Write, view: &View, big: bool, dtype: DType) -> Result<()> {
    let fortran = view.reversed();
    let unit = dtype.swap_unit();
    match fortran.as_c_bytes() {
        Some(bytes) if !big || unit == 1 => put(out, bytes, "NIfTI voxels"),
        _ => fortran
            .stream(out, BUF, |b| {
                if big && unit > 1 {
                    swap_in_place(b, unit)
                }
            })
            .map_err(write_err("NIfTI voxels")),
    }
}

/// Header and voxels to `out`; `big` says the view's elements are big-endian.
pub fn write(out: &mut impl Write, view: &View, big: bool, s: &Spec) -> Result<()> {
    check_view(view, s)?;
    put(out, &header(s)?, "the NIfTI header")?;
    voxels(out, view, big, s.dtype)
}

/// The 348-byte `.hdr` of a `Nifti1Pair`: the single-file header with magic `ni1`, vox_offset 0
/// and no extension flag.
pub fn pair_header(s: &Spec) -> Result<[u8; PAIR_HEADER_LEN]> {
    let mut h = header(s)?;
    h[MAGIC1..MAGIC1 + 4].copy_from_slice(b"ni1\0");
    h[NIFTI1.at[3]..NIFTI1.at[3] + 4].copy_from_slice(&0.0f32.to_le_bytes());
    Ok(h[..PAIR_HEADER_LEN].try_into().expect("352 >= 348"))
}

/// A `Nifti1Pair`: the header to `hdr`, the voxels alone to `img`.
pub fn write_pair(
    hdr: &mut impl Write,
    img: &mut impl Write,
    view: &View,
    big: bool,
    s: &Spec,
) -> Result<()> {
    check_view(view, s)?;
    put(hdr, &pair_header(s)?, "the NIfTI pair header")?;
    voxels(img, view, big, s.dtype)
}

#[cfg(test)]
#[path = "nifti_writer_tests.rs"]
mod tests;
