//! The sample bytes of a volume file, shared by MetaImage, NRRD and GIPL: raw bytes read in place
//! with `pread`, or a zlib (MetaImage) or gzip (NRRD, GIPL) body streamed into the caller's buffer.
//!
//! A raw body reads only the selected runs, and the gaps between short neighbours through one
//! 64 KiB window. A compressed one is decoded forward and stops within 8 KiB of the last selected
//! byte. Peak memory is the output plus that window, or the decoder's (flate2: 32 KiB of history
//! and a 32 KiB input buffer) plus two 8 KiB buffers. With the reader cache on, a
//! partial read of a body that fits the budget inflates the whole body once into the cache, so
//! later planes are copies rather than a re-decode of every byte before them. That read needs the
//! whole declared body, so a stream truncated after the plane raises there and not uncached; the
//! end-of-stream checks stay with full reads either way. A full read must end where the header
//! says: no element beyond the declared count, and for zlib exactly the declared compressed length.
//! Declared sizes are checked against the file before any byte is decoded. No `unsafe`.

use super::convert::swap_in_place;
use super::error::{Error, Result};
use super::read_cache::{self, BlockKey, BodyKey, FileId};
use super::volume_gather::Picked;
use flate2::read::{MultiGzDecoder, ZlibDecoder};
use std::borrow::Borrow;
use std::fs::File;
use std::io::{self, BufRead, BufReader, ErrorKind, Read, Seek, SeekFrom};
use std::os::unix::fs::FileExt;
use std::path::{Component, Path, PathBuf};

/// DEFLATE expands at most 1032:1, so a declared size above that cannot be a valid stream.
const DEFLATE_MAX_RATIO: u64 = 1032;
/// Decoded bytes a selection of several runs may hold beyond the run it is filling.
const AHEAD: usize = 8 << 10;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Encoding {
    Raw,
    Zlib,
    Gzip,
}

/// Where and how the stored elements are laid out.
#[derive(Clone, Copy, Debug)]
pub struct Stored {
    /// Byte offset of element 0 in the file.
    pub start: u64,
    pub encoding: Encoding,
    /// Compressed bytes from `start`; `None` means the rest of the file.
    pub packed: Option<u64>,
    /// Bytes per element.
    pub elem: usize,
    pub big_endian: bool,
    /// Elements in the whole stored array.
    pub total: usize,
    /// Decoded bytes to discard before the first element of a compressed body (NRRD `byte skip`
    /// on gzip counts decompressed bytes, as pynrrd and SimpleITK read it). Zero for raw bodies.
    pub decoded_skip: u64,
}

/// The bytes `[pos, end)` of an owned or borrowed file as a `Read` over `pread`.
pub struct Span<F: Borrow<File>> {
    file: F,
    pos: u64,
    end: u64,
}

impl<F: Borrow<File>> Span<F> {
    pub fn new(file: F, start: u64, len: u64) -> Self {
        Span {
            file,
            pos: start,
            end: start.saturating_add(len),
        }
    }
}

impl<F: Borrow<File>> Read for Span<F> {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        let want = buf.len().min((self.end - self.pos) as usize);
        if want == 0 {
            return Ok(0);
        }
        let file: &File = self.file.borrow();
        let n = file.read_at(&mut buf[..want], self.pos)?;
        self.pos += n as u64;
        Ok(n)
    }
}

pub struct Body {
    file: File,
    stored: Stored,
    packed: u64,
    sel: Picked,
}

impl Body {
    /// The selection `sel` of the stored array, checked against the file.
    pub fn open(file: File, stored: Stored, sel: Picked) -> Result<Self> {
        let raw = (stored.total as u64)
            .checked_mul(stored.elem as u64)
            .ok_or_else(|| Error::Value("data size overflows".into()))?;
        if stored.encoding == Encoding::Raw && stored.decoded_skip != 0 {
            return Err(Error::Value(
                "a decoded skip applies to compressed bodies only".into(),
            ));
        }
        let (first, len) = (sel.start, sel.len);
        if first.checked_add(len).is_none_or(|end| end > stored.total) {
            return Err(Error::Index(format!(
                "selection {first}+{len} outside {} stored elements",
                stored.total
            )));
        }
        let len = file.metadata()?.len();
        let start = stored.start;
        let packed = match stored.encoding {
            Encoding::Raw => {
                if start.checked_add(raw).is_none_or(|end| end > len) {
                    return Err(Error::Value(format!(
                        "the header declares {raw} data bytes from byte {start}, but the file has {len} bytes"
                    )));
                }
                0
            }
            _ => {
                let p = stored.packed.unwrap_or(len.saturating_sub(start));
                if start.checked_add(p).is_none_or(|end| end > len) {
                    return Err(Error::Value(format!(
                        "the compressed body ({p} bytes) runs past the end of the file ({len} bytes)"
                    )));
                }
                let decoded = raw.saturating_add(stored.decoded_skip);
                if decoded > p.saturating_mul(DEFLATE_MAX_RATIO).saturating_add(64) {
                    return Err(Error::Value(format!(
                        "the header declares {decoded} bytes from {p} compressed bytes, beyond DEFLATE's {DEFLATE_MAX_RATIO}:1 limit"
                    )));
                }
                p
            }
        };
        Ok(Body {
            file,
            stored,
            packed,
            sel,
        })
    }

    /// Decode the selection into `out`, exactly `sel.n * elem` bytes, native byte order.
    pub fn read_into(self, out: &mut [u8]) -> Result<()> {
        let Body {
            mut file,
            stored,
            packed,
            sel,
        } = self;
        let elem = stored.elem;
        let want = sel
            .n
            .checked_mul(elem)
            .ok_or_else(|| Error::Value("selection size overflows".into()))?;
        if out.len() != want {
            return Err(Error::Value(format!(
                "output buffer holds {} bytes, the selection needs {want}",
                out.len()
            )));
        }
        // Checked against the file in `open`.
        let raw_len = stored.total as u64 * elem as u64;
        let whole = sel.gather.is_none() && sel.len == stored.total;
        if want == 0 && !whole {
            return Ok(());
        }
        if stored.encoding == Encoding::Raw {
            sel.read_file(&file, stored.start, elem, out)?;
        } else if whole || raw_len > read_cache::budget() {
            inflate(&mut file, &stored, packed, &sel, out, whole)?;
        } else {
            // A part of a stream is reached only by decoding what precedes it: decode the whole
            // body once into the cache, so each later plane is a copy.
            let key = BodyKey {
                start: stored.start,
                encoding: stored.encoding,
                packed,
                decoded_skip: stored.decoded_skip,
                raw_len,
            };
            let key = BlockKey::Body(FileId::of(&file)?, key);
            let (fd, at) = (std::os::fd::AsRawFd::as_raw_fd(&file), stored.start);
            let fp = move || read_cache::fingerprint_fd(fd, at, packed);
            let every = Picked::all(stored.total);
            let block = read_cache::decoded(key, &fp, || {
                let mut all = vec![0u8; raw_len as usize];
                inflate(&mut file, &stored, packed, &every, &mut all, false)?;
                Ok(all)
            })?;
            let part = block
                .get(sel.start * elem..(sel.start + sel.len) * elem)
                .ok_or_else(|| Error::Value("selection lies outside the decoded body".into()))?;
            sel.copy(part, elem, out);
        }
        if stored.big_endian && elem > 1 {
            swap_in_place(out, elem);
        }
        Ok(())
    }
}

/// Decode the selected elements of the compressed body into `out`; `whole` also checks the end.
fn inflate(
    file: &mut File,
    stored: &Stored,
    packed: u64,
    sel: &Picked,
    out: &mut [u8],
    whole: bool,
) -> Result<()> {
    file.seek(SeekFrom::Start(stored.start))?;
    let body = file.take(packed);
    if stored.encoding == Encoding::Zlib {
        let mut z = ZlibDecoder::new(body);
        fill_selection(&mut z, stored, sel, out)?;
        if whole {
            finish(&mut z)?;
            let used = z.total_in();
            if used != packed {
                return Err(Error::Value(format!(
                    "the zlib stream uses {used} of its {packed} declared compressed bytes"
                )));
            }
        }
    } else {
        let mut g = MultiGzDecoder::new(body);
        fill_selection(&mut g, stored, sel, out)?;
        if whole {
            finish(&mut g)?;
        }
    }
    Ok(())
}

/// Discard up to `n` bytes of `dec` and return how many it held; fewer than `n` means the stream
/// ended. The caller owns the error text, the position and any rewind.
pub fn skip_forward<R: Read>(dec: &mut R, n: u64) -> io::Result<u64> {
    io::copy(&mut dec.by_ref().take(n), &mut io::sink())
}

/// Fill `out` with the selection from the decoder `d`, which stands at the body's first byte.
fn fill_selection<R: Read>(d: &mut R, stored: &Stored, sel: &Picked, out: &mut [u8]) -> Result<()> {
    let mut lead = stored.decoded_skip;
    // Many short runs are served from a buffer; one run is decoded straight into `out`.
    let ahead = if sel.gather.is_some() { AHEAD } else { 0 };
    let d = &mut BufReader::with_capacity(ahead, d);
    sel.read_forward(stored.elem, out, |gap, part| {
        fill(d, std::mem::take(&mut lead) + gap, part)
    })
}

/// Discard `skip` decoded bytes, then fill `out` exactly.
fn fill<R: Read>(d: &mut BufReader<R>, skip: u64, out: &mut [u8]) -> Result<()> {
    let end = skip.saturating_add(out.len() as u64);
    if end <= d.buffer().len() as u64 {
        out.copy_from_slice(&d.buffer()[skip as usize..end as usize]);
        d.consume(end as usize);
        return Ok(());
    }
    let n = skip_forward(d, skip).map_err(corrupt)?;
    if n != skip {
        return Err(Error::Value(
            "the compressed stream ends inside the selection".into(),
        ));
    }
    d.read_exact(out).map_err(|e| match e.kind() {
        ErrorKind::UnexpectedEof => Error::Value(
            "the compressed stream ends before the elements the header declares".into(),
        ),
        _ => corrupt(e),
    })
}

/// The stream must end here: one more byte is more data than the header declares.
fn finish<R: Read>(d: &mut R) -> Result<()> {
    let mut probe = [0u8; 1];
    match d.read(&mut probe).map_err(corrupt)? {
        0 => Ok(()),
        _ => Err(Error::Value(
            "the compressed stream holds more elements than the header declares".into(),
        )),
    }
}

/// Every error while decoding is a data error: flate2 reports corrupt input as an `Other` I/O
/// error, and a failing disk is named in the message too. Raw reads keep their `Io` error.
fn corrupt(e: io::Error) -> Error {
    Error::Value(format!("corrupt compressed data: {e}"))
}

/// `name` resolved against the directory of `header`. Absolute paths, `..` and an empty name
/// raise, so a header cannot point a reader outside its own directory.
pub fn sibling_path(header: &Path, name: &str) -> Result<PathBuf> {
    let rel = Path::new(name);
    let normal = rel
        .components()
        .all(|c| matches!(c, Component::Normal(_) | Component::CurDir));
    if !normal || rel.components().next().is_none() {
        return Err(Error::Value(format!(
            "data file {name:?} must be a relative path below the header's directory (no `..`, no absolute path)"
        )));
    }
    Ok(header.parent().unwrap_or(Path::new("")).join(rel))
}
