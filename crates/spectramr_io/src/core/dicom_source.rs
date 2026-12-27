//! Where a DICOM file's bytes live: a path or a buffer. Every DICOM reader (header, pixels,
//! named elements) takes a [`Source`] and works through the one [`Handle`] that opens it, so
//! nothing downstream branches on the kind; `dicom_bytes.rs` decides how those bytes are framed.
//! Host-side I/O: there is no device path.

use super::dicom::{Error, bad};
use super::dicom_bytes::Framing;
use super::dicom_tags::err_at;
use super::read_cache::FileId;
use super::staged;
use super::uninit;
use std::fmt;
use std::fs::File;
use std::io::{Cursor, Read, Seek, SeekFrom};
use std::os::unix::fs::FileExt;
use std::path::{Path, PathBuf};
use std::sync::Arc;

type Res<T> = Result<T, Error>;

/// Stands for the path in messages about a buffer.
pub const BUFFER: &str = "<buffer>";
/// Bytes of a source that framing is decided from: preamble, `DICM`, and a first element.
pub const HEAD: usize = 132;

/// One DICOM file (or, for a path that is a directory, a series), on disk or in memory.
#[derive(Clone)]
pub enum Source {
    Path(PathBuf),
    Bytes(Arc<[u8]>),
}

impl Default for Source {
    fn default() -> Self {
        Source::Path(PathBuf::new())
    }
}

impl fmt::Debug for Source {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Source::Path(p) => write!(f, "Path({})", p.display()),
            Source::Bytes(b) => write!(f, "Bytes({} bytes)", b.len()),
        }
    }
}

impl Source {
    pub fn file(path: impl Into<PathBuf>) -> Self {
        Source::Path(path.into())
    }

    /// The path, or [`BUFFER`]: what a message names.
    pub fn label(&self) -> &Path {
        match self {
            Source::Path(p) => p,
            Source::Bytes(_) => Path::new(BUFFER),
        }
    }

    /// The directory of a series: only a path can be one.
    pub fn series_dir(&self) -> Option<&Path> {
        match self {
            Source::Path(p) if p.is_dir() => Some(p),
            _ => None,
        }
    }

    /// `force` reads one file, so a series directory refuses it.
    pub fn refuse_series(&self, force: bool) -> Res<()> {
        if force && self.series_dir().is_some() {
            return bad(format!(
                "{}: force=True reads one file, not a series directory",
                self.label().display()
            ));
        }
        Ok(())
    }

    pub fn open(&self) -> Res<Handle<'_>> {
        let io = match self {
            Source::Path(p) => Io::File(staged::open(p).map_err(|e| err_at(p, e))?),
            Source::Bytes(b) => Io::Mem(b),
        };
        Ok(Handle { src: self, io })
    }
}

/// `n` bytes of `d` from offset `at`; a span past the end is `UnexpectedEof`.
fn span(d: &[u8], at: u64, n: usize) -> std::io::Result<&[u8]> {
    let a = usize::try_from(at).map_err(|_| std::io::ErrorKind::UnexpectedEof)?;
    let e = a.checked_add(n).ok_or(std::io::ErrorKind::UnexpectedEof)?;
    d.get(a..e)
        .ok_or_else(|| std::io::ErrorKind::UnexpectedEof.into())
}

enum Io<'a> {
    File(File),
    Mem(&'a [u8]),
}

/// An opened [`Source`]: its length, head, an offset read, and the stream the parser reads.
pub struct Handle<'a> {
    pub(super) src: &'a Source,
    io: Io<'a>,
}

impl<'a> Handle<'a> {
    pub fn label(&self) -> &Path {
        self.src.label()
    }

    fn size(&self) -> Res<u64> {
        match &self.io {
            Io::File(f) => Ok(f.metadata().map_err(|e| err_at(self.label(), e))?.len()),
            Io::Mem(d) => Ok(d.len() as u64),
        }
    }

    /// The identity of the opened file (the source's, for a node-local copy); none for a buffer.
    pub fn id(&self) -> Res<Option<FileId>> {
        match &self.io {
            Io::File(f) => FileId::of(f).map(Some),
            Io::Mem(_) => Ok(None),
        }
    }

    /// The first bytes (up to 132) of the source, and its length (one `fstat` for both).
    pub fn head(&self) -> Res<(Vec<u8>, u64)> {
        match &self.io {
            Io::File(f) => {
                let len = self.size()?;
                let n = len.min(HEAD as u64) as usize;
                let mut v = vec![0; n];
                f.read_exact_at(&mut v, 0)
                    .map_err(|e| err_at(self.label(), e))?;
                Ok((v, len))
            }
            Io::Mem(d) => Ok((d[..d.len().min(HEAD)].to_vec(), d.len() as u64)),
        }
    }

    /// Fills `buf` from offset `at`; a source too short is `UnexpectedEof`.
    pub fn read_at(&self, buf: &mut [u8], at: u64) -> std::io::Result<()> {
        match &self.io {
            Io::File(f) => uninit::read_exact_at_par(f, buf, at),
            Io::Mem(d) => {
                buf.copy_from_slice(span(d, at, buf.len())?);
                Ok(())
            }
        }
    }

    /// `n` bytes from offset `at`, never zero-filled first.
    pub fn read_vec(&self, at: u64, n: usize) -> Res<Vec<u8>> {
        let at_label = |e: std::io::Error| err_at(self.label(), e);
        match &self.io {
            Io::File(f) => {
                let mut v = Vec::with_capacity(n);
                uninit::pread_exact_par(f, &mut v.spare_capacity_mut()[..n], at)
                    .map_err(at_label)?;
                // SAFETY: pread_exact_par filled all `n` bytes of the spare capacity.
                unsafe { v.set_len(n) };
                Ok(v)
            }
            Io::Mem(d) => Ok(span(d, at, n).map_err(at_label)?.to_vec()),
        }
    }

    /// The bytes as the parser takes them: `framing`'s lead, then the source from its skip.
    pub fn reader<'b>(&'b self, framing: &'b Framing) -> Res<Box<dyn Read + 'b>> {
        let lead = Cursor::new(framing.lead());
        match &self.io {
            Io::File(f) => {
                let mut f = f;
                f.seek(SeekFrom::Start(framing.skip() as u64))
                    .map_err(|e| err_at(self.label(), e))?;
                Ok(Box::new(lead.chain(f)))
            }
            Io::Mem(d) => Ok(Box::new(lead.chain(&d[framing.skip().min(d.len())..]))),
        }
    }
}
