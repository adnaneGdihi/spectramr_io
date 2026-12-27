//! Atomic publication of a written file, as `shared.utils.safe_io.atomic_publish`: the parent is
//! created, the bytes go to a unique hidden sibling that keeps the target's suffix
//! (`.{stem}.{host}.{pid}.{hex}{suffix}`, `.nii.gz` kept whole), the sibling is fsynced and
//! renamed over the target, and on any error it is removed. A reader sees the old file or the new
//! one, never part of one. The directory is not fsynced, as the owner does not. [`write_to`] lets
//! the caller choose that or a plain in-place write, for a caller that publishes itself.

use super::error::{Error, Result};
use std::fs::{self, File};
use std::io::{self, BufWriter, Write};
use std::path::{Path, PathBuf};

/// The formats the plane's encoders write: `data/plane/writers/registry.py` refuses to register an
/// encoder under any other name, and `plane_table()` lists them.
pub const FORMATS: [&str; 7] = ["h5", "nifti", "nifti_gz", "npy", "npz", "png", "png_grid"];

/// The formats a plane spec's writer may name: spectraMR's `data.modes.infer.output.format`
/// (`WriterFormat`), the ones its `OutputWriter` writes. The other `FORMATS` are encoders only.
pub const OUTPUT_FORMATS: [&str; 3] = ["h5", "nifti", "npy"];

/// The options such a writer carries: the `ModeOutputSchema` fields bar `format` (the kind), read
/// by `OutputWriter`. Each has a schema default, so none is required.
pub const OUTPUT_OPTIONS: [&str; 3] = ["filename_template", "multi_channel", "temporal"];

/// The write buffer between an encoder and the temp file.
pub const BUF: usize = 1 << 20;

/// `(stem, suffix)` of a file name; `.gz` keeps its inner extension (`.nii.gz`).
pub fn split_suffix(name: &str) -> (&str, &str) {
    // `os.path.splitext`: leading dots belong to the stem.
    let ext = |s: &str| {
        let lead = s.len() - s.trim_start_matches('.').len();
        s[lead..].rfind('.').map_or(s.len(), |i| lead + i)
    };
    let i = ext(name);
    if &name[i..] == ".gz" {
        let j = ext(&name[..i]);
        if j < i {
            return (&name[..j], &name[j..]);
        }
    }
    (&name[..i], &name[i..])
}

fn host() -> String {
    let mut buf = [0u8; 256];
    // SAFETY: `buf` is writable for its length; gethostname NUL-terminates within it or fails.
    let rc = unsafe { libc::gethostname(buf.as_mut_ptr().cast(), buf.len()) };
    let end = buf.iter().position(|&c| c == 0).unwrap_or(buf.len());
    let name = if rc == 0 { &buf[..end] } else { b"host" };
    let name = String::from_utf8_lossy(name);
    name.split('.').next().unwrap_or("host").to_owned()
}

/// Sixteen bytes from the kernel's random source.
pub(super) fn random16() -> Result<[u8; 16]> {
    let mut b = [0u8; 16];
    // SAFETY: `b` is writable for its length.
    let n = unsafe { libc::getrandom(b.as_mut_ptr().cast(), b.len(), 0) };
    if n != b.len() as isize {
        return Err(Error::Io(format!(
            "getrandom failed: {}",
            io::Error::last_os_error()
        )));
    }
    Ok(b)
}

fn token() -> Result<String> {
    Ok(random16()?.iter().map(|x| format!("{x:02x}")).collect())
}

/// The unique temp sibling of `path` (the owner's `_temp_sibling`).
pub fn temp_sibling(path: &Path) -> Result<PathBuf> {
    let name = path
        .file_name()
        .and_then(|n| n.to_str())
        .ok_or_else(|| Error::Value(format!("{}: not a UTF-8 file name", path.display())))?;
    let (stem, suffix) = split_suffix(name);
    let pid = std::process::id();
    Ok(path.with_file_name(format!(".{stem}.{}.{pid}.{}{suffix}", host(), token()?)))
}

fn io_err(what: &str, path: &Path, e: io::Error) -> Error {
    Error::Io(format!("{what} {}: {e}", path.display()))
}

/// A written temp sibling of `path`, a file (fsynced but for [`publish_checked`]) or a folder. Dropping it removes the
/// temp (a panic in the encoder included) unless [`Staged::commit`] renamed it.
struct Staged<'p> {
    temp: PathBuf,
    path: &'p Path,
    published: bool,
}

impl Drop for Staged<'_> {
    fn drop(&mut self) {
        if !self.published {
            let _ = match self.temp.is_dir() {
                true => fs::remove_dir_all(&self.temp),
                false => fs::remove_file(&self.temp),
            };
        }
    }
}

impl Staged<'_> {
    fn commit(mut self) -> Result<()> {
        fs::rename(&self.temp, self.path)
            .map_err(|e| io_err("cannot rename onto", self.path, e))?;
        self.published = true;
        Ok(())
    }
}

fn stage(
    path: &Path,
    write: impl FnOnce(&mut BufWriter<File>) -> Result<()>,
    sync: bool,
) -> Result<Staged<'_>> {
    if let Some(dir) = path.parent().filter(|d| !d.as_os_str().is_empty()) {
        fs::create_dir_all(dir).map_err(|e| io_err("cannot create", dir, e))?;
    }
    let temp = temp_sibling(path)?;
    let file = File::options()
        .write(true)
        .create_new(true)
        .open(&temp)
        .map_err(|e| io_err("cannot create", &temp, e))?;
    let staged = Staged {
        temp,
        path,
        published: false,
    };
    let mut out = BufWriter::with_capacity(BUF, file);
    write(&mut out)?;
    let file = out
        .into_inner()
        .map_err(|e| io_err("cannot write", &staged.temp, e.into_error()))?;
    if sync {
        file.sync_all()
            .map_err(|e| io_err("cannot fsync", &staged.temp, e))?;
    }
    Ok(staged)
}

/// Write `path` through `write`, which fills the buffered temp file; then fsync and rename.
pub fn publish(path: &Path, write: impl FnOnce(&mut BufWriter<File>) -> Result<()>) -> Result<()> {
    stage(path, write, true)?.commit()
}

/// [`publish`] without the fsync, for a cache whose reader checks each file's content: a file a
/// crash left incomplete is then a miss, not a wrong value.
pub fn publish_checked(
    path: &Path,
    write: impl FnOnce(&mut BufWriter<File>) -> Result<()>,
) -> Result<()> {
    stage(path, write, false)?.commit()
}

/// [`publish`] of two files that are one object (a NIfTI `.hdr`/`.img` pair): both are written
/// before either is renamed, `data` first, so a failed write or rename of `data` leaves the old
/// `head`.
pub fn publish_pair(
    (head, write_head): (&Path, impl FnOnce(&mut BufWriter<File>) -> Result<()>),
    (data, write_data): (&Path, impl FnOnce(&mut BufWriter<File>) -> Result<()>),
) -> Result<()> {
    let h = stage(head, write_head, true)?;
    stage(data, write_data, true)?.commit()?;
    h.commit()
}

/// A folder published whole: `write` fills a hidden sibling, fsyncing its files itself, which is
/// then renamed onto `path`, a missing or empty folder.
pub fn publish_dir<T>(path: &Path, write: impl FnOnce(&Path) -> Result<T>) -> Result<T> {
    let io = |at: &Path, e| Error::Io(format!("{}: {e}", at.display()));
    let temp = temp_sibling(path)?;
    fs::create_dir_all(&temp).map_err(|e| io(&temp, e))?;
    let mut staged = Staged {
        temp,
        path,
        published: false,
    };
    let done = write(&staged.temp)?;
    fs::rename(&staged.temp, path).map_err(|e| io(path, e))?;
    staged.published = true;
    Ok(done)
}

/// A writer that counts the bytes it passes on and, for a zip member, their CRC-32 (a `u64`
/// count: `Crc::amount` is a u32 and wraps past 4 GiB).
pub struct Counted<W> {
    pub inner: W,
    pub n: u64,
    pub crc: Option<flate2::Crc>,
}

impl<W> Counted<W> {
    pub fn new(inner: W) -> Self {
        Counted {
            inner,
            n: 0,
            crc: None,
        }
    }

    pub fn with_crc(inner: W) -> Self {
        Counted {
            crc: Some(flate2::Crc::new()),
            ..Counted::new(inner)
        }
    }
}

impl<W: Write> Write for Counted<W> {
    fn write(&mut self, b: &[u8]) -> io::Result<usize> {
        let n = self.inner.write(b)?;
        if let Some(c) = &mut self.crc {
            c.update(&b[..n]);
        }
        self.n += n as u64;
        Ok(n)
    }

    fn flush(&mut self) -> io::Result<()> {
        self.inner.flush()
    }
}

/// An `io::Write` error as the library's, naming what was being written.
pub fn write_err(what: &str) -> impl Fn(io::Error) -> Error + '_ {
    move |e| Error::Io(format!("writing {what}: {e}"))
}

/// `bytes` to `out`, mapping the error.
pub fn put(out: &mut impl Write, bytes: &[u8], what: &str) -> Result<()> {
    out.write_all(bytes).map_err(write_err(what))
}

#[cfg(test)]
#[path = "publish_tests.rs"]
mod tests;
