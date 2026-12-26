//! DICOM output: a volume as a series of single-frame MR images (MR Image Storage, explicit VR
//! little endian), one file per slice, or one slice as one file.
//!
//! The array and affine are what the reader returns: (slice, row, column) samples, and a 4x4 that
//! maps (row, column, slice) to LPS millimetres. From its columns come PixelSpacing,
//! ImageOrientationPatient, SpacingBetweenSlices, SliceThickness (unless given) and each file's
//! ImagePositionPatient, as decimal strings of 16 characters. DICOM has no sheared stack, so
//! columns that are not orthogonal to 1e-4 raise. Pixels: `dicom_quantise.rs`; the rescale elements
//! make this a Standard Extended MR object, as vendors' own rescaled images are. Other elements:
//! `dicom_write_tags.rs`.
//!
//! A series is written to a hidden sibling folder, renamed onto `path` when complete; `path` must
//! not exist or be an empty folder, since images of two series in one folder do not read back.
//! Peak memory: one slice per thread.

use super::dicom_quantise::{Pixels, Stored};
use super::dicom_write_tags::{Series, common, new_uid, put, put_ds};
use super::error::Error;
use super::geometry::Affine;
use super::publish::{publish, temp_sibling, write_err};
use super::scoped_par;
use dicom_core::VR;
use dicom_core::value::PrimitiveValue;
use dicom_dictionary_std::{tags, uids};
use dicom_object::{FileMetaTableBuilder, InMemDicomObject as Obj};
use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};

type Res<T> = Result<T, Error>;

/// Columns further from orthogonal than this are a sheared grid.
const SHEAR: f64 = 1e-4;

struct Grid {
    iop: [f64; 6],
    ps: [f64; 2],
    step: [f64; 3],
    gap: f64,
    origin: [f64; 3],
}

fn grid(a: &Affine) -> Res<Grid> {
    let bad = |m: String| Err(Error::Value(format!("affine: {m}")));
    if a.iter().flatten().any(|v| !v.is_finite()) || a[3] != [0.0, 0.0, 0.0, 1.0] {
        return bad(format!("{a:?} is not a finite 4x4 ending in 0, 0, 0, 1"));
    }
    let col = |j: usize| [a[0][j], a[1][j], a[2][j]];
    let dot = |u: [f64; 3], v: [f64; 3]| u[0] * v[0] + u[1] * v[1] + u[2] * v[2];
    let len = [0, 1, 2].map(|j| dot(col(j), col(j)).sqrt());
    if len.contains(&0.0) {
        return bad("a column is zero".into());
    }
    let unit = [0, 1, 2].map(|j| col(j).map(|v| v / len[j]));
    for (i, j, what) in [
        (0, 1, "row and column"),
        (0, 2, "row and slice"),
        (1, 2, "column and slice"),
    ] {
        let c = dot(unit[i], unit[j]);
        if c.abs() > SHEAR {
            return bad(format!(
                "the {what} directions are not orthogonal (cosine {c:.2e}); resample onto a \
                 straight grid first"
            ));
        }
    }
    let (down, right) = (unit[0], unit[1]);
    Ok(Grid {
        iop: [right[0], right[1], right[2], down[0], down[1], down[2]],
        ps: [len[0], len[1]],
        step: col(2),
        gap: len[2],
        origin: col(3),
    })
}

/// What was written.
pub struct Report {
    pub files: Vec<PathBuf>,
    pub series_uid: String,
    pub stored: Stored,
    /// The largest `|stored * slope - value|` over the volume.
    pub max_error: f64,
}

/// Removes a half-written folder unless it was renamed into place.
struct Staged(Option<PathBuf>);

impl Drop for Staged {
    fn drop(&mut self) {
        if let Some(p) = &self.0 {
            let _ = fs::remove_dir_all(p);
        }
    }
}

fn image(base: &Obj, g: &Grid, k: usize, px: Vec<u8>, s: Stored) -> Res<Obj> {
    let mut o = base.clone();
    let at = std::array::from_fn::<f64, 3, _>(|i| g.origin[i] + g.step[i] * k as f64);
    put_ds(&mut o, tags::IMAGE_POSITION_PATIENT, &at);
    put(&mut o, tags::SOP_INSTANCE_UID, VR::UI, new_uid()?);
    put(&mut o, tags::INSTANCE_NUMBER, VR::IS, (k + 1).to_string());
    let (vr, v) = if s.size == 1 {
        let mut px = px;
        if !px.len().is_multiple_of(2) {
            px.push(0);
        }
        (VR::OB, PrimitiveValue::U8(px.into()))
    } else {
        let w = px.as_chunks::<2>().0;
        let w: Vec<u16> = w.iter().map(|b| u16::from_le_bytes(*b)).collect();
        (VR::OW, PrimitiveValue::U16(w.into()))
    };
    put(&mut o, tags::PIXEL_DATA, vr, v);
    Ok(o)
}

fn emit(o: Obj, out: &mut impl Write, what: &str) -> Res<()> {
    let meta = FileMetaTableBuilder::new().transfer_syntax(uids::EXPLICIT_VR_LITTLE_ENDIAN);
    let fail = |e: String| Error::Value(format!("{what}: {e}"));
    let file = o.with_meta(meta).map_err(|e| fail(e.to_string()))?;
    // `write_all` wraps `out` in its own buffer and drops it, which hides a failed last write.
    let mut bytes = Vec::new();
    file.write_all(&mut bytes)
        .map_err(|e| fail(e.to_string()))?;
    out.write_all(&bytes).map_err(write_err(what))
}

fn shared(shape: [usize; 3], g: &Grid, s: Stored, series: &Series) -> Res<Obj> {
    let mut o = common(series)?;
    put_ds(&mut o, tags::IMAGE_ORIENTATION_PATIENT, &g.iop);
    put_ds(&mut o, tags::PIXEL_SPACING, &g.ps);
    put_ds(&mut o, tags::SPACING_BETWEEN_SLICES, &[g.gap]);
    put_ds(
        &mut o,
        tags::SLICE_THICKNESS,
        &[series.thickness.unwrap_or(g.gap)],
    );
    let bits = 8 * s.size as u16;
    for (tag, v) in [
        (tags::SAMPLES_PER_PIXEL, 1),
        (tags::ROWS, shape[1] as u16),
        (tags::COLUMNS, shape[2] as u16),
        (tags::BITS_ALLOCATED, bits),
        (tags::BITS_STORED, bits),
        (tags::HIGH_BIT, bits - 1),
        (tags::PIXEL_REPRESENTATION, u16::from(s.signed)),
    ] {
        put(&mut o, tag, VR::US, v);
    }
    put(
        &mut o,
        tags::PHOTOMETRIC_INTERPRETATION,
        VR::CS,
        "MONOCHROME2",
    );
    if let Some(slope) = s.slope {
        put_ds(&mut o, tags::RESCALE_SLOPE, &[slope]);
        put_ds(&mut o, tags::RESCALE_INTERCEPT, &[0.0]);
        put(&mut o, tags::RESCALE_TYPE, VR::LO, "US");
    }
    Ok(o)
}

/// `(slices, rows, cols)` of a 2-D or 3-D array, as DICOM can hold them.
fn volume_shape(shape: &[usize]) -> Res<[usize; 3]> {
    let s = match *shape {
        [r, c] => [1, r, c],
        [n, r, c] => [n, r, c],
        _ => {
            return Err(Error::Value(format!(
                "a DICOM series is (slice, row, column) or (row, column), not {shape:?}; write \
                 each volume as its own series"
            )));
        }
    };
    if s.contains(&0) || s[1] > 65535 || s[2] > 65535 {
        return Err(Error::Value(format!(
            "shape {shape:?}: rows and columns are 1 to 65535, and there is at least one slice"
        )));
    }
    Ok(s)
}

/// Write `array` to `path`: a new folder, or, when `path` ends in `.dcm`, one single-slice file.
pub fn write(path: &Path, p: &Pixels<'_>, affine: &Affine, series: &Series) -> Res<Report> {
    let shape = volume_shape(p.view.shape())?;
    if series.thickness.is_some_and(|t| !t.is_finite() || t <= 0.0) {
        return Err(Error::Value("slice_thickness must be positive".into()));
    }
    let g = grid(affine)?;
    let ext = path.extension().unwrap_or_default();
    let single = ext.eq_ignore_ascii_case("dcm");
    if single && shape[0] != 1 {
        return Err(Error::Value(format!(
            "{}: a .dcm file holds one slice, not {}; give a folder",
            path.display(),
            shape[0]
        )));
    }
    let taken = path.is_file() || fs::read_dir(path).is_ok_and(|mut d| d.next().is_some());
    if !single && taken {
        return Err(Error::Value(format!(
            "{} exists and is not an empty folder; a series is written to a new one",
            path.display()
        )));
    }
    let stored = p.plan()?;
    let base = shared(shape, &g, stored, series)?;
    let uid = super::dicom_tags::text(&base, tags::SERIES_INSTANCE_UID).unwrap_or_default();
    let report = |files, max_error| Report {
        files,
        series_uid: uid,
        stored,
        max_error,
    };
    if single {
        let (px, err) = p.encode(0, stored);
        let o = image(&base, &g, 0, px, stored)?;
        publish(path, |out| emit(o, out, "the DICOM file"))?;
        return Ok(report(vec![path.to_owned()], err));
    }
    let io = |at: &Path, e: std::io::Error| Error::Io(format!("{}: {e}", at.display()));
    let temp = temp_sibling(path)?;
    fs::create_dir_all(&temp).map_err(|e| io(&temp, e))?;
    let mut staged = Staged(Some(temp.clone()));
    let width = shape[0].to_string().len().max(4);
    let names: Vec<(usize, String)> = (0..shape[0])
        .map(|k| (k, format!("IM{:0width$}.dcm", k + 1)))
        .collect();
    let errors = scoped_par::try_map(&names, |(k, name)| {
        let (px, err) = p.encode(*k, stored);
        let o = image(&base, &g, *k, px, stored)?;
        let at = temp.join(name);
        let mut f = fs::File::create(&at).map_err(|e| io(&at, e))?;
        emit(o, &mut f, name)?;
        f.sync_all().map_err(|e| io(&at, e))?;
        Ok::<f64, Error>(err)
    })?;
    fs::rename(&temp, path).map_err(|e| io(path, e))?;
    staged.0 = None;
    let files = names.iter().map(|(_, n)| path.join(n)).collect();
    Ok(report(files, errors.into_iter().fold(0.0, f64::max)))
}
