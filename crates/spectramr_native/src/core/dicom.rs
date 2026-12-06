//! One DICOM file's header and stored samples. Only native (uncompressed) transfer syntaxes
//! decode here; a compressed one raises naming its UID. Geometry and series ordering are in
//! `dicom_geometry.rs`, the selection and decode in `dicom_plan.rs`.

use super::dicom_acq::{Acq, acquisition};
use super::dicom_tags::{Plane, err_at, mosaic, one, planes, text, uint};
use dicom_core::value::{PrimitiveValue, Value};
use dicom_dictionary_std::tags;
use dicom_object::file::ReadPreamble;
use dicom_object::{DefaultDicomObject, OpenFileOptions};
use std::path::{Path, PathBuf};

pub const NATIVE_SYNTAXES: [&str; 3] = [
    "1.2.840.10008.1.2",   // implicit VR little endian
    "1.2.840.10008.1.2.1", // explicit VR little endian
    "1.2.840.10008.1.2.2", // explicit VR big endian
];

pub use super::error::Error;
use super::scoped_par;
type Res<T> = Result<T, Error>;
/// A malformed-file refusal (ValueError), shared by the DICOM modules.
pub(super) fn bad<T>(msg: String) -> Res<T> {
    Err(Error::Value(msg))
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
    pub high_bit: Option<u32>,
    pub signed: bool,
    pub photometric: Option<String>,
    pub thickness: Option<f64>,
    pub series_uid: String,
    /// One per frame: position, orientation, pixel spacing and rescale (`dicom_tags::planes`).
    pub planes: Vec<Plane>,
    pub acq: Acq,
}

/// Per-frame geometry a file of any size may always declare.
const PLANES_FLOOR: u64 = 1 << 20;

/// `have` is the file's length: it bounds the declared frames before anything is sized by them.
fn header_of(obj: &DefaultDicomObject, path: &Path, have: u64) -> Res<Header> {
    let need = |tag, name: &str| {
        uint(obj, tag, path)?.ok_or_else(|| err_at(path, format!("{name} is missing")))
    };
    let instance = match one(obj, tags::INSTANCE_NUMBER, path)? {
        Some(v) if v.fract() == 0.0 && v.abs() < 9.0e15 => Some(v as i64),
        Some(v) => {
            return bad(format!(
                "{}: InstanceNumber {v} is not an integer",
                path.display()
            ));
        }
        None => None,
    };
    if obj.get(tags::MODALITY_LUT_SEQUENCE).is_some() {
        return Err(err_at(
            path,
            "a Modality LUT Sequence is not supported natively",
        ));
    }
    if let Some(why) = mosaic(obj) {
        return Err(err_at(
            path,
            format!("{why}; a mosaic is not unpacked natively"),
        ));
    }
    let samples = uint(obj, tags::SAMPLES_PER_PIXEL, path)?.unwrap_or(1);
    if samples != 1 {
        return Err(err_at(
            path,
            format!("SamplesPerPixel {samples}; only one sample per pixel"),
        ));
    }
    let bits_alloc = need(tags::BITS_ALLOCATED, "BitsAllocated")? as u32;
    let frames = uint(obj, tags::NUMBER_OF_FRAMES, path)?.unwrap_or(1).max(1);
    let (rows, cols) = (need(tags::ROWS, "Rows")?, need(tags::COLUMNS, "Columns")?);
    // A zero factor would make the product below 0 and admit any frame count.
    if rows == 0 || cols == 0 {
        return bad(format!(
            "{}: Rows x Columns is {rows} x {cols}; both must be positive",
            path.display()
        ));
    }
    if ![8, 16, 32].contains(&bits_alloc) {
        return bad(format!(
            "{}: BitsAllocated {bits_alloc} unsupported",
            path.display()
        ));
    }
    // PixelData is not read yet: the file length bounds every allocation sized from the header.
    let declared = [rows, cols, frames, bits_alloc.div_ceil(8) as usize]
        .iter()
        .try_fold(1usize, |a, &n| a.checked_mul(n));
    if !declared.is_some_and(|n| n as u64 <= have) {
        return bad(format!(
            "{}: Rows x Columns x NumberOfFrames x BitsAllocated/8 = {} bytes exceeds the \
             file's {have} bytes",
            path.display(),
            declared.map_or("an overflowing number of".into(), |n| n.to_string())
        ));
    }
    // One-pixel frames would still let the per-frame planes outgrow the file many times over.
    let plane_bytes = frames.saturating_mul(std::mem::size_of::<Plane>());
    let cap = have.max(PLANES_FLOOR);
    if plane_bytes as u64 > cap {
        return bad(format!(
            "{}: {frames} frames need {plane_bytes} bytes of per-frame geometry, more than the \
             {cap} allowed for a file of {have} bytes",
            path.display()
        ));
    }
    Header {
        path: path.to_path_buf(),
        ts: obj.meta().transfer_syntax().to_string(),
        instance,
        rows,
        cols,
        frames,
        bits_alloc,
        bits_stored: uint(obj, tags::BITS_STORED, path)?.map_or(bits_alloc, |b| b as u32),
        high_bit: uint(obj, tags::HIGH_BIT, path)?.map(|b| b as u32),
        signed: need(tags::PIXEL_REPRESENTATION, "PixelRepresentation")? == 1,
        photometric: text(obj, tags::PHOTOMETRIC_INTERPRETATION),
        thickness: one(obj, tags::SLICE_THICKNESS, path)?,
        series_uid: text(obj, tags::SERIES_INSTANCE_UID).unwrap_or_default(),
        planes: planes(obj, frames, path)?,
        acq: acquisition(obj, path)?,
    }
    .checked()
}

impl Header {
    /// The image pixel module rules (PS3.3 C.7.6.3) this reader relies on.
    fn checked(self) -> Res<Self> {
        let p = self.path.display();
        if self.bits_stored == 0 || self.bits_stored > self.bits_alloc {
            return bad(format!("{p}: BitsStored {} invalid", self.bits_stored));
        }
        // HighBit is Type 1 (PS3.3 C.7.6.3): absent is as malformed as wrong.
        if self.high_bit != Some(self.bits_stored - 1) {
            let hb = self.high_bit.map_or("absent".into(), |h| h.to_string());
            return bad(format!(
                "{p}: HighBit {hb} with BitsStored {}; only HighBit = BitsStored - 1 is defined",
                self.bits_stored
            ));
        }
        match self.photometric.as_deref() {
            None | Some("MONOCHROME1" | "MONOCHROME2") => Ok(self),
            Some(other) => bad(format!(
                "{p}: PhotometricInterpretation {other}; only MONOCHROME1/2 are read"
            )),
        }
    }
    pub fn kind(&self) -> Kind {
        Kind(self.bits_alloc as usize / 8, self.signed)
    }
    pub fn big_endian(&self) -> bool {
        self.ts == NATIVE_SYNTAXES[2]
    }
    /// Bytes of one frame's stored samples; `None` when the product overflows.
    pub fn frame_len(&self) -> Option<usize> {
        [self.rows, self.cols, self.kind().0]
            .iter()
            .try_fold(1usize, |a, &n| a.checked_mul(n))
    }
    /// Bytes of stored samples the header declares; `None` when the product overflows.
    pub fn pixel_len(&self) -> Option<usize> {
        self.frame_len()?.checked_mul(self.frames)
    }
}

/// The file opened once, when it has the Part 10 preamble and `DICM` magic; `None` for a file
/// that is readable and is not one. A file that cannot be opened or read raises: skipping it
/// would return a series one slice short with a consistent affine.
pub(super) fn open_part10(path: &Path) -> Res<Option<std::fs::File>> {
    use std::io::{ErrorKind, Read, Seek, SeekFrom};
    let mut f = std::fs::File::open(path).map_err(|e| err_at(path, e))?;
    let mut head = [0u8; 132];
    match f.read_exact(&mut head) {
        Ok(()) => {}
        Err(e) if e.kind() == ErrorKind::UnexpectedEof => return Ok(None),
        Err(e) => return Err(err_at(path, e)),
    }
    if &head[128..] != b"DICM" {
        return Ok(None);
    }
    f.seek(SeekFrom::Start(0)).map_err(|e| err_at(path, e))?;
    Ok(Some(f))
}

pub fn read_header(path: &Path) -> Res<Header> {
    let f = open_part10(path)?
        .ok_or_else(|| err_at(path, "not a DICOM Part 10 file (no DICM magic)"))?;
    header_from(f, path)
}

/// Parse up to PixelData from the one open handle, then bound the declared size by its length.
fn header_from(f: std::fs::File, path: &Path) -> Res<Header> {
    let have = f.metadata().map_err(|e| err_at(path, e))?.len();
    let obj = OpenFileOptions::new()
        .read_preamble(ReadPreamble::Always)
        .read_until(tags::PIXEL_DATA)
        .from_reader(f)
        .map_err(|e| err_at(path, e))?;
    check_syntax(path, obj.meta().transfer_syntax())?;
    header_of(&obj, path, have)
}

/// Headers of every DICOM file in a directory, in file-name order; other files are skipped and
/// each file is opened once. Ordering is geometry's job.
pub fn series_headers(dir: &Path) -> Res<Vec<Header>> {
    let listing = std::fs::read_dir(dir).map_err(|e| err_at(dir, e))?;
    let mut files: Vec<PathBuf> = listing.filter_map(|e| e.ok().map(|e| e.path())).collect();
    files.retain(|f| f.is_file());
    files.sort();
    let hs = scoped_par::try_map(&files, |f| {
        open_part10(f)?.map(|h| header_from(h, f)).transpose()
    })?;
    let hs: Vec<Header> = hs.into_iter().flatten().collect();
    if hs.is_empty() {
        return bad(format!("{} holds no DICOM file", dir.display()));
    }
    Ok(hs)
}

/// Only native syntaxes decode here. Checked before the size bound, which a compressed file
/// fails by design, so the error names the syntax.
pub fn check_syntax(path: &Path, ts: &str) -> Res<()> {
    let ts = ts.trim_end_matches(['\0', ' ']);
    if !NATIVE_SYNTAXES.contains(&ts) {
        return bad(format!(
            "{}: transfer syntax {ts} is compressed or not native; this reader decodes only {:?}",
            path.display(),
            NATIVE_SYNTAXES
        ));
    }
    Ok(())
}

/// The stored samples of one file as the parser hands them over, never copied.
pub enum Samples {
    /// OB: bytes in the transfer syntax's byte order.
    Bytes(Vec<u8>),
    /// OW: 16-bit words already in host order (the parser byte-swapped them).
    Words(Vec<u16>),
}

/// The PixelData element of a file whose header [`read_header`] accepted; its length is checked.
pub fn pixel_samples(h: &Header) -> Res<Samples> {
    let mut obj = dicom_object::open_file(&h.path).map_err(|e| err_at(&h.path, e))?;
    let el = obj
        .take_element(tags::PIXEL_DATA)
        .map_err(|_| err_at(&h.path, "no PixelData (7FE0,0010)"))?;
    let need = h
        .pixel_len()
        .ok_or_else(|| err_at(&h.path, "the declared image size overflows"))?;
    let (s, have) = match el.into_value() {
        Value::Primitive(PrimitiveValue::U8(b)) => {
            let n = b.len();
            (Samples::Bytes(b.into_vec()), n)
        }
        Value::Primitive(PrimitiveValue::U16(w)) => {
            let n = w.len().saturating_mul(2);
            (Samples::Words(w.into_vec()), n)
        }
        _ => {
            return bad(format!(
                "{}: PixelData is not a native byte array",
                h.path.display()
            ));
        }
    };
    if have < need {
        let p = h.path.display();
        return bad(format!(
            "{p}: PixelData holds {have} bytes, the header needs {need}"
        ));
    }
    Ok(s)
}
