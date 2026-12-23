//! One DICOM file's header and stored samples. Only native (uncompressed) transfer syntaxes
//! decode here; a compressed one raises naming its UID. Geometry and series ordering are in
//! `dicom_geometry.rs`, the selection and decode in `dicom_plan.rs`.

use super::dicom_acq::{Acq, acquisition};
use super::dicom_bytes::{Framing, first_framing, parse};
use super::dicom_pixel_at::pixel_at;
pub use super::dicom_pixel_at::{Samples, pixel_samples};
pub use super::dicom_series::series_headers;
use super::dicom_source::{Handle, Source};
use super::dicom_tags::{Plane, err_at, mosaic, one, planes, text, uint};
use super::shape::count;
use dicom_dictionary_std::tags;
use dicom_object::DefaultDicomObject;
use std::path::Path;

pub const NATIVE_SYNTAXES: [&str; 3] = [
    "1.2.840.10008.1.2",   // implicit VR little endian
    "1.2.840.10008.1.2.1", // explicit VR little endian
    "1.2.840.10008.1.2.2", // explicit VR big endian
];

pub use super::error::Error;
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
    /// Where the file is, and how its bytes are framed for the parser.
    pub src: Source,
    pub framing: Framing,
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
    /// Offset in the source of the PixelData value when it is the last element (`dicom_pixel_at`).
    pub pixel_at: Option<u64>,
    /// Whether the bytes there are 8-bit samples in big-endian OW words, each pair swapped.
    pub swapped_pairs: bool,
}

/// Per-frame geometry a file of any size may always declare.
const PLANES_FLOOR: u64 = 1 << 20;

/// `have` is the source's length: it bounds the declared frames before anything is sized by them.
fn header_of(
    obj: &DefaultDicomObject,
    h: &Handle<'_>,
    framing: &Framing,
    have: u64,
) -> Res<Header> {
    let path = h.label();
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
    let declared = count(&[rows, cols, frames, bits_alloc.div_ceil(8) as usize]);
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
    let signed = match need(tags::PIXEL_REPRESENTATION, "PixelRepresentation")? {
        0 => false,
        1 => true,
        v => {
            return bad(format!(
                "{}: PixelRepresentation {v}; only 0 (unsigned) and 1 (signed) are defined",
                path.display()
            ));
        }
    };
    Header {
        src: h.src.clone(),
        framing: framing.clone(),
        ts: obj.meta().transfer_syntax().to_string(),
        instance,
        rows,
        cols,
        frames,
        bits_alloc,
        bits_stored: uint(obj, tags::BITS_STORED, path)?.map_or(bits_alloc, |b| b as u32),
        high_bit: uint(obj, tags::HIGH_BIT, path)?.map(|b| b as u32),
        signed,
        photometric: text(obj, tags::PHOTOMETRIC_INTERPRETATION),
        thickness: one(obj, tags::SLICE_THICKNESS, path)?,
        series_uid: text(obj, tags::SERIES_INSTANCE_UID).unwrap_or_default(),
        planes: planes(obj, frames, path)?,
        acq: acquisition(obj, path)?,
        pixel_at: None,
        swapped_pairs: false,
    }
    .checked()
}

impl Header {
    /// The image pixel module rules (PS3.3 C.7.6.3) this reader relies on.
    fn checked(self) -> Res<Self> {
        let p = self.path().display();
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
    /// The file's path, or `<buffer>`: what a message names.
    pub fn path(&self) -> &Path {
        self.src.label()
    }
    pub fn kind(&self) -> Kind {
        Kind(self.bits_alloc as usize / 8, self.signed)
    }
    pub fn big_endian(&self) -> bool {
        self.ts == NATIVE_SYNTAXES[2]
    }
    /// Bytes of one frame's stored samples; `None` when the product overflows.
    pub fn frame_len(&self) -> Option<usize> {
        count(&[self.rows, self.cols, self.kind().0])
    }
    /// Bytes of stored samples the header declares; `None` when the product overflows.
    pub fn pixel_len(&self) -> Option<usize> {
        self.frame_len()?.checked_mul(self.frames)
    }
}

/// The header of one DICOM file; `force` relaxes the framing (`dicom_bytes.rs`).
pub fn read_header(src: &Source, force: bool) -> Res<Header> {
    let h = src.open()?;
    let (head, have) = h.head()?;
    header_in(&h, &head, have, force)
}

/// Parse up to PixelData under the first framing that works, then bound the declared size by the
/// source's length.
pub(super) fn header_in(h: &Handle<'_>, head: &[u8], have: u64, force: bool) -> Res<Header> {
    first_framing(h, head, force, |framing| {
        let obj = parse(h, framing, true)?;
        check_syntax(h.label(), obj.meta().transfer_syntax())?;
        let mut hd = header_of(&obj, h, framing, have)?;
        if let Some((at, swapped)) = pixel_at(h, have, &hd) {
            (hd.pixel_at, hd.swapped_pairs) = (Some(at), swapped);
        }
        Ok(hd)
    })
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
