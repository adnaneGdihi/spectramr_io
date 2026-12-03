//! DICOM file or series to one array; reproduces `spectramr.data.readers.dicom` (pydicom
//! `pixel_array` + `apply_rescale`). Only native (uncompressed) transfer syntaxes decode here.

use super::scoped_par;
use dicom_core::Tag;
use dicom_core::value::{PrimitiveValue, Value};
use dicom_dictionary_std::tags;
use dicom_object::{DefaultDicomObject, OpenFileOptions};
use std::path::{Path, PathBuf};

pub const NATIVE_SYNTAXES: [&str; 3] = [
    "1.2.840.10008.1.2",   // implicit VR little endian
    "1.2.840.10008.1.2.1", // explicit VR little endian
    "1.2.840.10008.1.2.2", // explicit VR big endian
];

#[derive(Debug)]
pub enum Error {
    Index(String),
    Value(String),
}
type Res<T> = Result<T, Error>;
impl From<scoped_par::BadThreads> for Error {
    fn from(e: scoped_par::BadThreads) -> Self {
        Error::Value(e.0)
    }
}
fn bad<T>(msg: String) -> Res<T> {
    Err(Error::Value(msg))
}

/// One basic-index entry, as Python passed it.
#[derive(Clone, Copy, Debug)]
pub enum Ax {
    Int(isize),
    Slice(Option<isize>, Option<isize>, Option<isize>),
    Ellipsis,
}

/// Stored sample type: (bytes, signed). The output is this, or f64 once any slice is rescaled.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Kind(pub usize, pub bool);

#[derive(Clone, Debug, Default)]
pub struct Header {
    pub path: PathBuf,
    pub ts: String,
    pub instance: Option<i64>,
    pub rows: usize,
    pub cols: usize,
    pub frames: usize,
    pub bits_alloc: u32,
    pub bits_stored: u32,
    pub signed: bool,
    pub ipp: Option<Vec<f64>>,
    pub iop: Option<Vec<f64>>,
    pub pixel_spacing: Option<Vec<f64>>,
    pub thickness: Option<f64>,
    pub slope: Option<f64>,
    pub inter: Option<f64>,
    pub series_uid: String,
    pub has_lut: bool,
}

fn err_at(path: &Path, e: impl std::fmt::Display) -> Error {
    Error::Value(format!("{}: {e}", path.display()))
}

fn floats(obj: &DefaultDicomObject, tag: Tag, path: &Path) -> Res<Option<Vec<f64>>> {
    let Some(el) = obj.get(tag) else {
        return Ok(None);
    };
    if let Value::Primitive(PrimitiveValue::F64(v)) = el.value() {
        return Ok(Some(v.to_vec()));
    }
    let strs = el.value().to_multi_str().map_err(|e| err_at(path, e))?;
    let parsed: Result<Vec<f64>, _> = strs.iter().map(|s| s.trim().parse::<f64>()).collect();
    let v = parsed.map_err(|e| err_at(path, format!("tag {tag}: {e}")))?;
    Ok(if v.is_empty() { None } else { Some(v) })
}

fn one(obj: &DefaultDicomObject, tag: Tag, path: &Path) -> Res<Option<f64>> {
    Ok(floats(obj, tag, path)?.map(|v| v[0]))
}

/// A count or code: an integer in `0..=u32::MAX`, anything else raises.
fn uint(obj: &DefaultDicomObject, tag: Tag, path: &Path) -> Res<Option<usize>> {
    match one(obj, tag, path)? {
        Some(x) if x.fract() == 0.0 && (0.0..=f64::from(u32::MAX)).contains(&x) => {
            Ok(Some(x as usize))
        }
        Some(x) => Err(err_at(
            path,
            format!("tag {tag}: {x} is not an integer in 0..={}", u32::MAX),
        )),
        None => Ok(None),
    }
}

fn header_of(obj: &DefaultDicomObject, path: &Path) -> Res<Header> {
    let need = |tag, name: &str| {
        uint(obj, tag, path)?.ok_or_else(|| err_at(path, format!("{name} is missing")))
    };
    let instance = match one(obj, tags::INSTANCE_NUMBER, path)? {
        Some(v) if v.fract() == 0.0 => Some(v as i64),
        Some(v) => {
            return bad(format!(
                "{}: InstanceNumber {v} is not an integer",
                path.display()
            ));
        }
        None => None,
    };
    let bits_alloc = need(tags::BITS_ALLOCATED, "BitsAllocated")? as u32;
    Header {
        path: path.to_path_buf(),
        ts: obj.meta().transfer_syntax().to_string(),
        instance,
        rows: need(tags::ROWS, "Rows")?,
        cols: need(tags::COLUMNS, "Columns")?,
        frames: uint(obj, tags::NUMBER_OF_FRAMES, path)?.unwrap_or(1),
        bits_alloc,
        bits_stored: uint(obj, tags::BITS_STORED, path)?.map_or(bits_alloc, |b| b as u32),
        signed: need(tags::PIXEL_REPRESENTATION, "PixelRepresentation")? == 1,
        ipp: floats(obj, tags::IMAGE_POSITION_PATIENT, path)?,
        iop: floats(obj, tags::IMAGE_ORIENTATION_PATIENT, path)?,
        pixel_spacing: floats(obj, tags::PIXEL_SPACING, path)?,
        thickness: one(obj, tags::SLICE_THICKNESS, path)?,
        slope: one(obj, tags::RESCALE_SLOPE, path)?,
        inter: one(obj, tags::RESCALE_INTERCEPT, path)?,
        series_uid: obj
            .get(tags::SERIES_INSTANCE_UID)
            .map_or(String::new(), |e| {
                e.to_str()
                    .map_or(String::new(), |s| s.trim_end_matches(['\0', ' ']).into())
            }),
        has_lut: obj.get(tags::MODALITY_LUT_SEQUENCE).is_some(),
    }
    .checked(uint(obj, tags::SAMPLES_PER_PIXEL, path)?.unwrap_or(1))
}

impl Header {
    fn checked(self, samples: usize) -> Res<Self> {
        let p = self.path.display();
        if samples != 1 {
            return bad(format!(
                "{p}: SamplesPerPixel {samples}; only one sample per pixel"
            ));
        }
        if ![8, 16, 32].contains(&self.bits_alloc) {
            return bad(format!(
                "{p}: BitsAllocated {} unsupported",
                self.bits_alloc
            ));
        }
        if self.bits_stored == 0 || self.bits_stored > self.bits_alloc {
            return bad(format!("{p}: BitsStored {} invalid", self.bits_stored));
        }
        if self.has_lut {
            return bad(format!(
                "{p}: a Modality LUT Sequence is not supported natively"
            ));
        }
        if let Some(v) = &self.iop
            && v.len() != 6
        {
            return bad(format!(
                "{p}: ImageOrientationPatient has {} values",
                v.len()
            ));
        }
        for (name, v, n) in [
            ("ImagePositionPatient", &self.ipp, 3),
            ("PixelSpacing", &self.pixel_spacing, 2),
        ] {
            if v.as_ref().is_some_and(|v| v.len() != n) {
                return bad(format!("{p}: {name} needs {n} values"));
            }
        }
        Ok(self)
    }
    pub fn kind(&self) -> Kind {
        Kind(self.bits_alloc as usize / 8, self.signed)
    }
    pub fn big_endian(&self) -> bool {
        self.ts == NATIVE_SYNTAXES[2]
    }
    /// `pixel_array.shape`: frames are a leading axis only when there is more than one.
    pub fn shape(&self) -> Vec<usize> {
        let mut s = if self.frames > 1 {
            vec![self.frames]
        } else {
            vec![]
        };
        s.extend([self.rows, self.cols]);
        s
    }
    /// Bytes of stored samples the header declares; `None` when the product overflows.
    pub fn pixel_len(&self) -> Option<usize> {
        [self.frames.max(1), self.rows, self.cols, self.kind().0]
            .iter()
            .try_fold(1usize, |a, &n| a.checked_mul(n))
    }
    /// pydicom rescales only when both tags are present (`apply_rescale`).
    pub fn rescale(&self) -> Option<(f64, f64)> {
        self.slope.zip(self.inter)
    }
}

pub fn is_dicom_file(path: &Path) -> bool {
    use std::io::{Read, Seek, SeekFrom};
    let mut magic = [0u8; 4];
    path.is_file()
        && std::fs::File::open(path).is_ok_and(|mut f| {
            f.seek(SeekFrom::Start(128)).is_ok() && f.read_exact(&mut magic).is_ok()
        })
        && &magic == b"DICM"
}

pub fn read_header(path: &Path) -> Res<Header> {
    let obj = OpenFileOptions::new()
        .read_until(tags::PIXEL_DATA)
        .open_file(path)
        .map_err(|e| err_at(path, e))?;
    let h = header_of(&obj, path)?;
    check_syntax(&h)?;
    // PixelData is not read yet: the file length bounds every allocation sized from the header.
    let have = std::fs::metadata(path).map_err(|e| err_at(path, e))?.len();
    match h.pixel_len() {
        Some(need) if need as u64 <= have => Ok(h),
        need => bad(format!(
            "{}: Rows x Columns x NumberOfFrames x BitsAllocated/8 = {} bytes exceeds the \
             file's {have} bytes",
            path.display(),
            need.map_or("an overflowing number of".into(), |n| n.to_string())
        )),
    }
}

/// Headers of a series directory ordered by InstanceNumber; raises like the facade does.
pub fn series_headers(dir: &Path) -> Res<Vec<Header>> {
    let listing = std::fs::read_dir(dir).map_err(|e| err_at(dir, e))?;
    let mut files: Vec<PathBuf> = listing.filter_map(|e| e.ok().map(|e| e.path())).collect();
    files.retain(|f| is_dicom_file(f));
    files.sort();
    if files.is_empty() {
        return bad(format!("{} holds no DICOM file", dir.display()));
    }
    let mut hs: Vec<Header> = scoped_par::try_map(&files, |f| read_header(f))?;
    let missing: Vec<String> = hs
        .iter()
        .filter(|h| h.instance.is_none())
        .map(|h| {
            h.path
                .file_name()
                .unwrap_or_default()
                .to_string_lossy()
                .into_owned()
        })
        .collect();
    if !missing.is_empty() {
        let d = dir.display();
        return bad(format!(
            "{d}: InstanceNumber missing on {missing:?}; cannot order the series"
        ));
    }
    hs.sort_by_key(|h| h.instance);
    if hs.windows(2).any(|w| w[0].instance == w[1].instance) {
        return bad(format!(
            "{}: duplicate InstanceNumber; the folder mixes series",
            dir.display()
        ));
    }
    Ok(hs)
}

/// Only native syntaxes decode here. Checked before the size bound, which a compressed file
/// fails by design, so the error names the syntax.
pub fn check_syntax(h: &Header) -> Res<()> {
    if !NATIVE_SYNTAXES.contains(&h.ts.as_str()) {
        return bad(format!(
            "{}: transfer syntax {} is compressed or not native; this reader decodes only {:?}",
            h.path.display(),
            h.ts,
            NATIVE_SYNTAXES
        ));
    }
    Ok(())
}

/// Stored samples of one file whose header [`read_header`] accepted, as its raw byte stream.
pub fn pixel_bytes(h: &Header) -> Res<Vec<u8>> {
    let obj = dicom_object::open_file(&h.path).map_err(|e| err_at(&h.path, e))?;
    let el = obj
        .get(tags::PIXEL_DATA)
        .ok_or_else(|| err_at(&h.path, "no PixelData (7FE0,0010)"))?;
    let need = h
        .pixel_len()
        .ok_or_else(|| err_at(&h.path, "the declared image size overflows"))?;
    let mut bytes = match el.value() {
        Value::Primitive(PrimitiveValue::U8(b)) => b.to_vec(),
        // OW arrives decoded to u16 words; re-encode in the file's byte order.
        Value::Primitive(PrimitiveValue::U16(w)) if h.big_endian() => {
            w.iter().flat_map(|v| v.to_be_bytes()).collect()
        }
        Value::Primitive(PrimitiveValue::U16(w)) => {
            w.iter().flat_map(|v| v.to_le_bytes()).collect()
        }
        _ => {
            return bad(format!(
                "{}: PixelData is not a native byte array",
                h.path.display()
            ));
        }
    };
    if bytes.len() < need {
        let (p, n) = (h.path.display(), bytes.len());
        return bad(format!(
            "{p}: PixelData holds {n} bytes, the header needs {need}"
        ));
    }
    bytes.truncate(need);
    Ok(bytes)
}
