//! Byte access to a MAT v5 file for the v5 reader: a plain file at absolute offsets, or the body
//! of one `miCOMPRESSED` element inflated forward only. A compressed body has no random access,
//! so positions must not move backwards; the reader visits each element in ascending order.
//! Every tag is parsed with `tag`, which bounds its size against the enclosing element.

use super::error::{Error, Result};
use flate2::read::ZlibDecoder;
use std::fs::File;
use std::io::{self, Read};
use std::os::unix::fs::FileExt;

/// `miMATRIX` and `miCOMPRESSED` type codes.
pub const MI_MATRIX: u32 = 14;
pub const MI_COMPRESSED: u32 = 15;

/// The raw bytes of a compressed element, as a `Read` over the file.
pub struct Span<'f> {
    file: &'f File,
    pos: u64,
    end: u64,
}

impl Read for Span<'_> {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        let want = buf.len().min((self.end - self.pos) as usize);
        if want == 0 {
            return Ok(0);
        }
        let n = self.file.read_at(&mut buf[..want], self.pos)?;
        self.pos += n as u64;
        Ok(n)
    }
}

pub enum Bytes<'f> {
    Plain(&'f File),
    /// The inflated body; `at` is the logical position the decoder has reached.
    Zlib {
        dec: Box<ZlibDecoder<Span<'f>>>,
        at: u64,
    },
}

impl<'f> Bytes<'f> {
    /// A compressed element's body: `len` bytes of zlib stream at `start`.
    pub fn zlib(file: &'f File, start: u64, len: u64) -> Self {
        let span = Span {
            file,
            pos: start,
            end: start.saturating_add(len),
        };
        Bytes::Zlib {
            dec: Box::new(ZlibDecoder::new(span)),
            at: 0,
        }
    }

    /// Fills `buf` from logical position `pos`. A compressed body refuses to rewind.
    pub fn read(&mut self, pos: u64, buf: &mut [u8]) -> Result<()> {
        match self {
            Bytes::Plain(file) => file.read_exact_at(buf, pos).map_err(|e| match e.kind() {
                io::ErrorKind::UnexpectedEof => Error::Value("MAT file is truncated".into()),
                _ => Error::Io(e.to_string()),
            }),
            Bytes::Zlib { dec, at } => {
                if pos < *at {
                    return Err(Error::Value("internal: MAT stream read backwards".into()));
                }
                let skip = pos - *at;
                if skip > 0 {
                    let got = io::copy(&mut dec.by_ref().take(skip), &mut io::sink())
                        .map_err(inflate_err)?;
                    if got != skip {
                        return Err(Error::Value("compressed MAT element is truncated".into()));
                    }
                }
                dec.read_exact(buf).map_err(inflate_err)?;
                *at = pos + buf.len() as u64;
                Ok(())
            }
        }
    }
}

fn inflate_err(e: io::Error) -> Error {
    Error::Value(format!("corrupt or truncated zlib stream in MAT file: {e}"))
}

/// One element's tag: its type, its data bytes (`n` at logical `data`) and where the next
/// element starts. A small element keeps up to four data bytes inside its tag.
#[derive(Clone, Copy, Debug)]
pub struct Tag {
    pub mi: u32,
    pub n: u64,
    pub data: u64,
    pub end: u64,
    pub small: bool,
    /// A small element's data, which sits inside its tag and is already read.
    pub inline: [u8; 4],
}

pub fn word(b: &[u8], big: bool) -> u32 {
    let a = [b[0], b[1], b[2], b[3]];
    if big {
        u32::from_be_bytes(a)
    } else {
        u32::from_le_bytes(a)
    }
}

pub fn round8(n: u64) -> Result<u64> {
    n.checked_add(7)
        .map(|v| v & !7)
        .ok_or_else(|| Error::Value("MAT element size overflows".into()))
}

/// The tag at logical `at`, in the file's byte order.
pub fn tag(b: &mut Bytes, at: u64, big: bool) -> Result<Tag> {
    let mut h = [0u8; 8];
    b.read(at, &mut h)?;
    let (w0, w1) = (word(&h[..4], big), word(&h[4..], big));
    if w0 >> 16 != 0 {
        let n = u64::from(w0 >> 16);
        if n > 4 {
            return Err(Error::Value(format!(
                "MAT small element of {n} bytes at {at}"
            )));
        }
        return Ok(Tag {
            mi: w0 & 0xFFFF,
            n,
            data: at + 4,
            end: at + 8,
            small: true,
            inline: [h[4], h[5], h[6], h[7]],
        });
    }
    let n = u64::from(w1);
    let data = at + 8;
    let end = data
        .checked_add(round8(n)?)
        .ok_or_else(|| Error::Value("MAT element overflows".into()))?;
    Ok(Tag {
        mi: w0,
        n,
        data,
        end,
        small: false,
        inline: [0; 4],
    })
}

/// Whether `t` lies inside an enclosing element that ends at `stop`.
pub fn inside(t: &Tag, stop: u64) -> Result<()> {
    let data_end = t.data.saturating_add(t.n);
    if data_end > stop {
        return Err(Error::Value(format!(
            "MAT element ({} bytes) overruns its parent",
            t.n
        )));
    }
    Ok(())
}
