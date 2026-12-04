//! `.npy`, and `.npz` members (a zip of `.npy`), as a `Reader`: format versions 1-3, either byte
//! order, C or Fortran order, plain numeric dtypes. The selection is pread straight into the
//! caller's buffer (one read for a whole array) and swapped in place when the file's byte order
//! is not this machine's. Object arrays would need pickle and are refused, as is every dtype
//! without an exact native element type.
//!
//! Runs: the selection is pread run by run, a whole array in one pread. Consecutive runs under
//! 4 KiB, each starting after and within 4 KiB of the previous run's end, form a group whose span
//! is at most 64 KiB and which holds at most 4096 runs. A group of three or more runs is one pread
//! of exactly its span; a group of one or two is read run by run, so a pair never costs a window.
//!
//! Peak memory: `.npy` and stored `.npz` = output + min(64 KiB, group span) + 16 KiB of run
//! offsets; deflated `.npz` = output + the inflated member (zip has no random access into a
//! deflate stream). Sizes from the header and the zip directory are checked
//! against the file length before anything is allocated. No threads; the byte swap is
//! `multiversion` SIMD over the contiguous output.
//!
//! Equivalence: bitwise against `np.load` (native/tests/test_npy.py). Differences, each pinned:
//! - the array comes back native-endian; `disk_dtype` keeps the stored order
//!   (`test_npy_matches_np_load`);
//! - object, string, datetime, float16 and structured dtypes raise `NotImplementedError`
//!   instead of unpickling or converting (`test_planted_violations_raise`).

use super::convert::swap_in_place;
use super::dtype::DType;
use super::error::{Error, Result};
use super::npz::{self, Member};
use super::reader::{Attr, Attrs, Layout, Order, Reader, no_geometry, shape_attr};
use super::select::{Dim, Selector, for_each_run, out_shape, resolve};
use std::fs::File;
use std::os::unix::fs::FileExt;
use std::path::Path;

const MAGIC: &[u8] = b"\x93NUMPY";
/// Largest span of one group read shared by short runs.
const WINDOW: usize = 64 << 10;
/// Runs shorter than this that start within this of the previous run's end join its group.
const SMALL_RUN: usize = 4 << 10;
/// Runs one group holds at most.
const MAX_GROUP: usize = 4096;
/// A group is read as one span only from this many runs on.
const MIN_GROUP: usize = 3;

/// Short runs collected for one read of their span; `at` is where the first lands in the output.
#[derive(Default)]
struct Group {
    lo: usize,
    len: usize,
    at: usize,
    offs: Vec<u32>,
    buf: Vec<u8>,
}

impl Group {
    fn end(&self) -> usize {
        self.lo + self.offs.last().map_or(0, |&o| o as usize) + self.len
    }

    /// Whether the run `(lo, len)` extends this group.
    fn takes(&self, lo: usize, len: usize) -> bool {
        !self.offs.is_empty()
            && len == self.len
            && len < SMALL_RUN
            && self.offs.len() < MAX_GROUP
            && lo >= self.end()
            && lo - self.end() <= SMALL_RUN
            && lo + len - self.lo <= WINDOW
    }

    /// Reads the group's runs into `out` (its runs are consecutive there) and empties it.
    fn flush(&mut self, f: &File, base: u64, out: &mut [u8]) -> Result<()> {
        let n = self.offs.len();
        if n >= MIN_GROUP {
            self.buf.resize(self.end() - self.lo, 0);
            f.read_exact_at(&mut self.buf, base + self.lo as u64)?;
            for (i, &o) in self.offs.iter().enumerate() {
                let (o, at) = (o as usize, self.at + i * self.len);
                out[at..at + self.len].copy_from_slice(&self.buf[o..o + self.len]);
            }
        } else {
            for (i, &o) in self.offs.iter().enumerate() {
                let at = self.at + i * self.len;
                let src = base + (self.lo + o as usize) as u64;
                f.read_exact_at(&mut out[at..at + self.len], src)?;
            }
        }
        self.offs.clear();
        Ok(())
    }
}

enum Data {
    /// The file and the offset of the first element.
    File(File, u64),
    /// An inflated npz member, from its first element.
    Memory(Vec<u8>),
}

pub struct Npy {
    data: Data,
    descr: String,
    dtype: DType,
    swap: bool,
    fortran: bool,
    shape: Vec<usize>,
    dims: Vec<Dim>,
    key: Option<String>,
}

/// `descr` to the element type and whether it is stored big-endian.
fn parse_descr(descr: &str) -> Result<(DType, bool)> {
    let (order, code) = match descr.as_bytes().first() {
        Some(b'<' | b'>' | b'|' | b'=') => descr.split_at(1),
        _ => ("=", descr),
    };
    let big = order == ">" || (order == "=" && cfg!(target_endian = "big"));
    let dtype = match code {
        "b1" | "?" => DType::Bool,
        "i1" => DType::I8,
        "u1" => DType::U8,
        "i2" => DType::I16,
        "u2" => DType::U16,
        "i4" => DType::I32,
        "u4" => DType::U32,
        "i8" => DType::I64,
        "u8" => DType::U64,
        "f4" => DType::F32,
        "f8" => DType::F64,
        "c8" => DType::C64,
        "c16" => DType::C128,
        _ => {
            let what = match code.as_bytes().first() {
                Some(b'O') => "object arrays need pickle, which this reader never runs",
                Some(b'U') => "unicode strings",
                Some(b'S' | b'a') => "byte strings",
                Some(b'V') => "void/structured records",
                Some(b'M' | b'm') => "datetime64/timedelta64",
                Some(b'f' | b'c' | b'g') => "this float width (float16, longdouble)",
                _ => "this dtype",
            };
            return Err(Error::Unsupported(format!("dtype {descr:?}: {what}")));
        }
    };
    Ok((dtype, big))
}

/// The text after `'key':` in the header dict, leading spaces dropped.
fn field<'a>(text: &'a str, key: &str) -> Result<&'a str> {
    [format!("'{key}':"), format!("\"{key}\":")]
        .iter()
        .find_map(|k| {
            text.find(k.as_str())
                .map(|i| text[i + k.len()..].trim_start())
        })
        .ok_or_else(|| Error::Value(format!("npy header has no {key:?}: {text:?}")))
}

/// `(descr, fortran_order, shape)` from the header's dict literal.
fn parse_header(text: &str) -> Result<(String, bool, Vec<usize>)> {
    let bad = |what: &str| Error::Value(format!("npy header {what}: {text:?}"));
    let d = field(text, "descr")?;
    if d.starts_with('[') {
        return Err(Error::Unsupported(
            "structured dtype (descr is a list of fields)".into(),
        ));
    }
    let quote = d.chars().next().filter(|c| *c == '\'' || *c == '"');
    let quote = quote.ok_or_else(|| bad("descr is not a string"))?;
    let end = d[1..]
        .find(quote)
        .ok_or_else(|| bad("descr is unterminated"))?;
    let descr = d[1..1 + end].to_owned();
    let f = field(text, "fortran_order")?;
    let fortran = match (f.starts_with("True"), f.starts_with("False")) {
        (true, _) => true,
        (_, true) => false,
        _ => return Err(bad("fortran_order is not a bool")),
    };
    let s = field(text, "shape")?;
    let inner = s
        .strip_prefix('(')
        .and_then(|s| s.split(')').next())
        .ok_or_else(|| bad("shape is not a tuple"))?;
    let shape = inner
        .split(',')
        .map(str::trim)
        .filter(|t| !t.is_empty())
        .map(|t| {
            t.parse::<usize>()
                .map_err(|_| bad("shape holds a non-integer"))
        })
        .collect::<Result<Vec<_>>>()?;
    Ok((descr, fortran, shape))
}

/// One past the header's last byte, from the first (up to 12) bytes of a `.npy` stream.
fn header_end(pre: &[u8]) -> Result<usize> {
    if pre.len() < 10 || !pre.starts_with(MAGIC) {
        return Err(Error::Value(
            "not a .npy stream (bad magic or short header)".into(),
        ));
    }
    match pre[6] {
        1 => Ok(10 + usize::from(u16::from_le_bytes([pre[8], pre[9]]))),
        2 | 3 if pre.len() >= 12 => {
            Ok(12 + u32::from_le_bytes([pre[8], pre[9], pre[10], pre[11]]) as usize)
        }
        v => Err(Error::Unsupported(format!(".npy format version {v}"))),
    }
}

/// The header bytes (magic through the dict) of the stream at `offset` of `file`.
fn read_head(file: &File, offset: u64, have: u64) -> Result<Vec<u8>> {
    let mut pre = vec![0u8; have.min(12) as usize];
    file.read_exact_at(&mut pre, offset)?;
    let end = header_end(&pre)?;
    if end as u64 > have {
        return Err(Error::Value(format!(
            "truncated: the npy header needs {end} bytes, the stream has {have}"
        )));
    }
    let mut head = vec![0u8; end];
    file.read_exact_at(&mut head, offset)?;
    Ok(head)
}

impl Npy {
    fn new(
        data: Data,
        head: &[u8],
        have: u64,
        sel: &Selector,
        key: Option<String>,
    ) -> Result<Self> {
        let start = header_end(head)?;
        let from = if head[6] == 1 { 10 } else { 12 };
        let text = head.get(from..start).filter(|_| start as u64 <= have);
        let text = text.ok_or_else(|| Error::Value("truncated npy header".into()))?;
        let (descr, fortran, shape) = parse_header(&String::from_utf8_lossy(text))?;
        let (dtype, big) = parse_descr(&descr)?;
        let total = shape
            .iter()
            .try_fold(dtype.size(), |a, &n| a.checked_mul(n));
        let need = total.and_then(|t| t.checked_add(start));
        if need.is_none_or(|n| (n as u64) > have) {
            return Err(Error::Value(format!(
                "truncated: shape {shape:?} of {descr} needs {need:?} bytes, the stream has {have}"
            )));
        }
        let data = match data {
            Data::File(f, base) => Data::File(f, base + start as u64),
            Data::Memory(mut m) => Data::Memory(m.split_off(start)),
        };
        Ok(Npy {
            data,
            dims: resolve(&sel.items, &shape)?,
            swap: big != cfg!(target_endian = "big") && dtype.size() > 1,
            descr,
            dtype,
            fortran,
            shape,
            key,
        })
    }

    fn from_member(file: File, m: Member, sel: &Selector) -> Result<Self> {
        let key = Some(m.key.clone());
        match npz::read_member(file, &m)? {
            npz::Bytes::Stored(file, offset) => {
                let head = read_head(&file, offset, m.size)?;
                Self::new(Data::File(file, offset), &head, m.size, sel, key)
            }
            npz::Bytes::Inflated(buf) => {
                let head = buf[..buf.len().min(12)].to_vec();
                let head = buf[..header_end(&head)?.min(buf.len())].to_vec();
                let have = buf.len() as u64;
                Self::new(Data::Memory(buf), &head, have, sel, key)
            }
        }
    }
}

impl Reader for Npy {
    const FORMAT: &'static str = "npy";

    /// A `.npy` file, or the array `sel.key` of a `.npz` (its only array when `None`).
    fn open(path: &Path, sel: &Selector) -> Result<Self> {
        let file = File::open(path)?;
        let have = file.metadata()?.len();
        let mut magic = [0u8; 4];
        let got = file.read_at(&mut magic, 0)?;
        if magic[..got].starts_with(b"PK") {
            let m = npz::member(&file, path, sel.key.as_deref())?;
            return Self::from_member(file, m, sel);
        }
        if sel.key.is_some() {
            return Err(Error::Value(format!(
                "{} is a .npy file; key= names an array of a .npz",
                path.display()
            )));
        }
        let head = read_head(&file, 0, have)?;
        Self::new(Data::File(file, 0), &head, have, sel, None)
    }

    fn layout(&self) -> Layout {
        let order = if self.fortran { Order::F } else { Order::C };
        Layout {
            dtype: self.dtype,
            shape: out_shape(&self.dims),
            order,
        }
    }

    fn attrs(&self) -> Result<Attrs> {
        let mut a: Attrs = vec![
            ("source_format".into(), "npy".into()),
            ("shape_on_disk".into(), shape_attr(&self.shape)),
            ("disk_dtype".into(), Attr::Dtype(self.descr.clone())),
        ];
        a.extend(no_geometry());
        if let Some(k) = &self.key {
            a.push(("key".into(), k.as_str().into()));
        }
        Ok(a)
    }

    fn read_into(self, out: &mut [u8]) -> Result<()> {
        let size = self.dtype.size();
        // A Fortran array is the C array of the reversed shape; its output is Fortran too.
        let (mut shape, mut dims) = (self.shape.clone(), self.dims.clone());
        if self.fortran {
            shape.reverse();
            dims.reverse();
        }
        let mut at = 0;
        let mut group = Group::default();
        for_each_run(&shape, &dims, |s, n| {
            let (lo, len) = (s * size, n * size);
            match &self.data {
                Data::File(f, base) => {
                    if !group.takes(lo, len) {
                        group.flush(f, *base, out)?;
                        (group.lo, group.len, group.at) = (lo, len, at);
                    }
                    // `takes` bounds the offset by WINDOW, so it fits.
                    group.offs.push((lo - group.lo) as u32);
                }
                Data::Memory(m) => out[at..at + len].copy_from_slice(&m[lo..lo + len]),
            }
            at += len;
            Ok::<(), Error>(())
        })?;
        if let Data::File(f, base) = &self.data {
            group.flush(f, *base, out)?;
        }
        if self.swap {
            swap_in_place(&mut out[..at], self.dtype.swap_unit());
        }
        Ok(())
    }
}
