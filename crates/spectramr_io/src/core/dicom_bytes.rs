//! How the bytes of a DICOM file, on disk or in memory, are framed for the Part 10 parser.
//! Without `force` they follow the rules of a file: 128-byte preamble, `DICM`, a file meta group,
//! a native transfer syntax. With `force` (pydicom's `dcmread(force=True)`) a missing preamble, a
//! missing `DICM`, or a missing file meta group is accepted; a bare data set is read as explicit
//! VR little endian when its first element carries a VR code, else as implicit VR little endian,
//! and as the other if that one does not parse. Only native syntaxes decode (`dicom.rs`).
//!
//! The one framing step, [`candidates`], serves a path and a buffer alike: a Part 10 source is
//! framed the same strict way with or without `force`, so `force` costs a file with a preamble
//! nothing. The decoder reads through a prefix (a synthesised `DICM` + meta group) chained to the
//! source from `skip`, so the bytes are never copied again.

use super::dicom::{Error, NATIVE_SYNTAXES, bad};
use super::dicom_source::{HEAD, Handle};
use super::dicom_tags::err_at;
use dicom_dictionary_std::tags;
use dicom_object::file::ReadPreamble;
use dicom_object::{DefaultDicomObject, FileMetaTableBuilder, OpenFileOptions};
use std::borrow::Cow;
use std::path::Path;

type Res<T> = Result<T, Error>;

const MAGIC: &[u8; 4] = b"DICM";

/// How to present a source to the Part 10 parser.
#[derive(Clone, Debug)]
pub struct Framing {
    /// Bytes of the source to skip (the preamble).
    skip: usize,
    /// Fed to the parser before the source from `skip`: `DICM` and, for a bare data set, a meta
    /// group.
    lead: Cow<'static, [u8]>,
}

/// A file with its preamble and `DICM`.
pub const PART10: Framing = Framing {
    skip: 128,
    lead: Cow::Borrowed(&[]),
};

impl Default for Framing {
    fn default() -> Self {
        PART10
    }
}

impl Framing {
    pub fn skip(&self) -> usize {
        self.skip
    }

    pub fn lead(&self) -> &[u8] {
        &self.lead
    }
}

/// The meta group of a file whose transfer syntax is `ts`, after the `DICM` magic.
fn lead_for(ts: &str, label: &Path) -> Res<Cow<'static, [u8]>> {
    let meta = FileMetaTableBuilder::new()
        .transfer_syntax(ts)
        .media_storage_sop_class_uid("")
        .media_storage_sop_instance_uid("")
        .build()
        .map_err(|e| err_at(label, e))?;
    let mut lead = MAGIC.to_vec();
    meta.write(&mut lead).map_err(|e| err_at(label, e))?;
    Ok(lead.into())
}

fn is_vr(b: &[u8]) -> bool {
    b.len() == 2 && b.iter().all(u8::is_ascii_uppercase)
}

/// Whether `head` (a source's first bytes) is a Part 10 preamble followed by `DICM`.
pub fn is_part10(head: &[u8]) -> bool {
    head.len() >= HEAD && &head[HEAD - 4..HEAD] == MAGIC
}

/// The ways a source can be presented to the parser, most likely first, each with a label.
/// `head` is the source's first bytes (up to 132); `label` names it in messages.
pub fn candidates(head: &[u8], force: bool, label: &Path) -> Res<Vec<(&'static str, Framing)>> {
    let frame = |skip, lead: Cow<'static, [u8]>| Framing { skip, lead };
    if is_part10(head) {
        return Ok(vec![("part 10", PART10)]);
    }
    if !force {
        return bad(format!(
            "{}: not a DICOM Part 10 file (no DICM magic); force=True reads a stream without one",
            label.display()
        ));
    }
    if head.len() < 8 {
        return bad(format!(
            "{}: {} bytes are not a DICOM data set",
            label.display(),
            head.len()
        ));
    }
    if &head[..4] == MAGIC {
        return Ok(vec![("part 10", frame(0, Cow::Borrowed(&[])))]);
    }
    // (0002,0000) leads a file meta group whose magic was cut off.
    if head[..4] == [2, 0, 0, 0] {
        return Ok(vec![("part 10", frame(0, Cow::Borrowed(&MAGIC[..])))]);
    }
    let implicit = (
        "implicit VR",
        frame(0, lead_for(NATIVE_SYNTAXES[0], label)?),
    );
    let explicit = (
        "explicit VR",
        frame(0, lead_for(NATIVE_SYNTAXES[1], label)?),
    );
    Ok(if is_vr(&head[4..6]) {
        vec![explicit, implicit]
    } else {
        vec![implicit, explicit]
    })
}

/// The source parsed under `framing`, to PixelData or whole.
pub fn parse(h: &Handle<'_>, framing: &Framing, to_pixels: bool) -> Res<DefaultDicomObject> {
    let mut o = OpenFileOptions::new().read_preamble(ReadPreamble::Never);
    if to_pixels {
        o = o.read_until(tags::PIXEL_DATA);
    }
    o.from_reader(h.reader(framing)?)
        .map_err(|e| err_at(h.label(), e))
}

/// `read` applied to each way the source can be framed, the first that parses wins; when every
/// one fails the errors are all reported.
pub fn first_framing<T>(
    h: &Handle<'_>,
    head: &[u8],
    force: bool,
    read: impl Fn(&Framing) -> Res<T>,
) -> Res<T> {
    let mut failed = Vec::new();
    for (label, f) in candidates(head, force, h.label())? {
        match read(&f) {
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
        "{}: the bare data set parses neither way ({})",
        h.label().display(),
        said.join("; ")
    ))
}

#[cfg(test)]
#[path = "dicom_bytes_tests.rs"]
mod tests;
