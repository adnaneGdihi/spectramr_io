//! Where a DICOM file's bytes live: a path or a buffer. Every DICOM reader (header, pixels,
//! named elements) takes a [`Source`] and works through the one [`Handle`] that opens it, so
//! nothing downstream branches on the kind; `dicom_bytes.rs` decides how those bytes are framed.
//! Host-side I/O: there is no device path.

use super::dicom::{Error, bad};
use super::dicom_bytes::Framing;
use super::dicom_tags::err_at;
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
const HEAD: usize = 132;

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

    /// A directory of files: only a path can be one.
    pub fn is_series(&self) -> bool {
        matches!(self, Source::Path(p) if p.is_dir())
    }

    /// `force` reads one file, so a series directory refuses it.
    pub fn refuse_series(&self, force: bool) -> Res<()> {
        if force && self.is_series() {
            return bad(format!(
                "{}: force=True reads one file, not a series directory",
                self.label().display()
            ));
        }
        Ok(())
    }

    pub fn open(&self) -> Res<Handle<'_>> {
        let io = match self {
            Source::Path(p) => Io::File(File::open(p).map_err(|e| err_at(p, e))?),
            Source::Bytes(b) => Io::Mem(b),
        };
        Ok(Handle { src: self, io })
    }
}

enum Io<'a> {
    File(File),
    Mem(&'a [u8]),
}

/// An opened [`Source`]: its length, head, an offset read, and the stream the parser reads.
pub struct Handle<'a> {
    src: &'a Source,
    io: Io<'a>,
}

impl<'a> Handle<'a> {
    pub fn source(&self) -> &'a Source {
        self.src
    }

    pub fn label(&self) -> &Path {
        self.src.label()
    }

    pub fn size(&self) -> Res<u64> {
        match &self.io {
            Io::File(f) => Ok(f.metadata().map_err(|e| err_at(self.label(), e))?.len()),
            Io::Mem(d) => Ok(d.len() as u64),
        }
    }

    /// The first bytes (up to 132) of the source.
    pub fn head(&self) -> Res<Vec<u8>> {
        match &self.io {
            Io::File(f) => {
                let n = self.size()?.min(HEAD as u64) as usize;
                let mut v = vec![0; n];
                f.read_exact_at(&mut v, 0)
                    .map_err(|e| err_at(self.label(), e))?;
                Ok(v)
            }
            Io::Mem(d) => Ok(d[..d.len().min(HEAD)].to_vec()),
        }
    }

    /// Fills `buf` from offset `at`; a source too short is `UnexpectedEof`.
    pub fn read_at(&self, buf: &mut [u8], at: u64) -> std::io::Result<()> {
        match &self.io {
            Io::File(f) => f.read_exact_at(buf, at),
            Io::Mem(d) => {
                let end = usize::try_from(at)
                    .ok()
                    .and_then(|a| Some((a, a.checked_add(buf.len())?)))
                    .filter(|&(_, e)| e <= d.len());
                let (a, e) = end.ok_or(std::io::ErrorKind::UnexpectedEof)?;
                buf.copy_from_slice(&d[a..e]);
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
                uninit::pread_exact(f, &mut v.spare_capacity_mut()[..n], at).map_err(at_label)?;
                // SAFETY: pread_exact filled all `n` bytes of the spare capacity.
                unsafe { v.set_len(n) };
                Ok(v)
            }
            Io::Mem(_) => {
                let mut v = vec![0; n];
                self.read_at(&mut v, at).map_err(at_label)?;
                Ok(v)
            }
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
