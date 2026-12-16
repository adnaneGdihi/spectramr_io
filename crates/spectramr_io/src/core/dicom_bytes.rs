//! A DICOM file held in memory. Without `force` the bytes follow the rules of a file: 128-byte
//! preamble, `DICM`, a file meta group, a native transfer syntax. With `force` (pydicom's
//! `dcmread(force=True)`) a missing preamble, a missing `DICM`, or a missing file meta group is
//! accepted; a bare data set is read as explicit VR little endian when its first element carries
//! a VR code, else as implicit VR little endian, and as the other if that one does not parse.
//! Only native syntaxes decode, as for a file (`dicom.rs`). Host-side I/O: there is no device path.
//!
//! The decoder reads from the bytes through a prefix (a synthesised `DICM` + meta group) chained
//! to the caller's slice, so the buffer is never copied again. Cost: the header pass parses up to
//! PixelData and `pixel_samples` parses the whole object a second time; `pixel_at` is a file
//! offset and does not apply.

use super::dicom::{Error, Header, NATIVE_SYNTAXES, bad, check_syntax, header_of};
use super::dicom_tags::err_at;
use dicom_dictionary_std::tags;
use dicom_object::file::ReadPreamble;
use dicom_object::{DefaultDicomObject, FileMetaTableBuilder, OpenFileOptions};
use std::fmt;
use std::fs::File;
use std::io::{Cursor, Read};
use std::path::Path;
use std::sync::Arc;

type Res<T> = Result<T, Error>;

/// Stands for the path in messages about a buffer.
pub const BUFFER: &str = "<buffer>";
const MAGIC: &[u8; 4] = b"DICM";

/// The bytes a header was parsed from, and how to present them to the Part 10 parser.
#[derive(Clone)]
pub struct Mem {
    data: Arc<[u8]>,
    /// Bytes of `data` to skip (the preamble).
    skip: usize,
    /// Fed to the parser before `data[skip..]`: `DICM` and, for a bare data set, a meta group.
    lead: Arc<[u8]>,
}

impl fmt::Debug for Mem {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "Mem({} bytes)", self.data.len())
    }
}

impl Mem {
    fn reader(&self) -> impl Read + '_ {
        Cursor::new(&self.lead[..]).chain(&self.data[self.skip..])
    }

    fn parse(&self, to_pixels: bool) -> Res<DefaultDicomObject> {
        let mut o = OpenFileOptions::new().read_preamble(ReadPreamble::Never);
        if to_pixels {
            o = o.read_until(tags::PIXEL_DATA);
        }
        o.from_reader(self.reader())
            .map_err(|e| err_at(Path::new(BUFFER), e))
    }

    /// The whole object, PixelData included.
    pub fn object(&self) -> Res<DefaultDicomObject> {
        self.parse(false)
    }
}

/// The meta group of a file whose transfer syntax is `ts`, after the `DICM` magic.
fn lead_for(ts: &str) -> Res<Arc<[u8]>> {
    let meta = FileMetaTableBuilder::new()
        .transfer_syntax(ts)
        .media_storage_sop_class_uid("")
        .media_storage_sop_instance_uid("")
        .build()
        .map_err(|e| err_at(Path::new(BUFFER), e))?;
    let mut lead = MAGIC.to_vec();
    meta.write(&mut lead)
        .map_err(|e| err_at(Path::new(BUFFER), e))?;
    Ok(lead.into())
}

fn is_vr(b: &[u8]) -> bool {
    b.len() == 2 && b.iter().all(u8::is_ascii_uppercase)
}

/// The ways `data` can be presented to the parser, most likely first, each with a label.
fn candidates(data: &Arc<[u8]>, force: bool) -> Res<Vec<(&'static str, Mem)>> {
    let mem = |skip, lead: &[u8]| Mem {
        data: data.clone(),
        skip,
        lead: lead.into(),
    };
    if data.len() >= 132 && &data[128..132] == MAGIC {
        return Ok(vec![("part 10", mem(128, &[]))]);
    }
    if !force {
        return bad(format!(
            "{BUFFER}: not a DICOM Part 10 file (no DICM magic); force=True reads a stream without one"
        ));
    }
    if data.len() < 8 {
        return bad(format!(
            "{BUFFER}: {} bytes are not a DICOM data set",
            data.len()
        ));
    }
    if &data[..4] == MAGIC {
        return Ok(vec![("part 10", mem(0, &[]))]);
    }
    // (0002,0000) leads a file meta group whose magic was cut off.
    if data[..4] == [2, 0, 0, 0] {
        return Ok(vec![("part 10", mem(0, MAGIC))]);
    }
    let implicit = ("implicit VR", mem(0, &lead_for(NATIVE_SYNTAXES[0])?));
    let explicit = ("explicit VR", mem(0, &lead_for(NATIVE_SYNTAXES[1])?));
    Ok(if is_vr(&data[4..6]) {
        vec![explicit, implicit]
    } else {
        vec![implicit, explicit]
    })
}

fn header_of_mem(m: Mem) -> Res<Header> {
    let path = Path::new(BUFFER);
    let obj = m.parse(true)?;
    check_syntax(path, obj.meta().transfer_syntax())?;
    let mut h = header_of(&obj, path, m.data.len() as u64)?;
    h.mem = Some(m);
    Ok(h)
}

/// `read` applied to each way `data` can be presented, the first that parses wins; when every
/// one fails the errors are all reported.
fn first_candidate<T>(data: &Arc<[u8]>, force: bool, read: impl Fn(Mem) -> Res<T>) -> Res<T> {
    let mut failed = Vec::new();
    for (label, m) in candidates(data, force)? {
        match read(m) {
            Ok(v) => return Ok(v),
            Err(e) => failed.push((label, e)),
        }
    }
    if failed.len() == 1 {
        return Err(failed.remove(0).1);
    }
    let said = failed
        .iter()
        .map(|(l, e)| format!("{l}: {e}"))
        .collect::<Vec<_>>();
    bad(format!(
        "{BUFFER}: the bare data set parses neither way ({})",
        said.join("; ")
    ))
}

/// The header of an in-memory DICOM file; `force` relaxes the framing as described above.
pub fn header_from_bytes(data: Arc<[u8]>, force: bool) -> Res<Header> {
    first_candidate(&data, force, header_of_mem)
}

/// The data set up to PixelData of an in-memory file, whatever its transfer syntax: no pixel is
/// decoded, so the native-syntax check of `header_from_bytes` does not apply.
pub fn object_from_bytes(data: Arc<[u8]>, force: bool) -> Res<DefaultDicomObject> {
    first_candidate(&data, force, |m| m.parse(true))
}

/// A regular file's bytes, for `force=True` on a path; a directory (a series) raises. The `Arc`
/// is filled in place, so the file is never held twice.
pub fn read_file(path: &Path) -> Res<Arc<[u8]>> {
    if path.is_dir() {
        return bad(format!(
            "{}: force=True reads one file, not a series directory",
            path.display()
        ));
    }
    let io = |e: std::io::Error| err_at(path, e);
    let mut f = File::open(path).map_err(io)?;
    let len = usize::try_from(f.metadata().map_err(io)?.len()).unwrap_or(usize::MAX);
    let mut raw = Arc::<[u8]>::new_uninit_slice(len);
    Arc::get_mut(&mut raw)
        .expect("a fresh Arc is unshared")
        .fill(std::mem::MaybeUninit::new(0));
    // SAFETY: every byte was just initialised to zero.
    let mut data = unsafe { raw.assume_init() };
    let buf = Arc::get_mut(&mut data).expect("a fresh Arc is unshared");
    let mut got = 0;
    while got < len {
        match f.read(&mut buf[got..]).map_err(io)? {
            0 => break,
            n => got += n,
        }
    }
    // A file that shrank since `metadata` is cut to what was read, as `fs::read` would.
    Ok(if got < len {
        Arc::from(&buf[..got])
    } else {
        data
    })
}

#[cfg(test)]
#[path = "dicom_bytes_tests.rs"]
mod tests;
