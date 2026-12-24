//! MATLAB v5 `.mat` variables as a `Reader`: one named variable, or a field of a 1x1 struct
//! (`"var/field"`), numeric or complex, in MATLAB's dims and memory order (`Order::F`). The
//! header is parsed without decoding data; data is decoded by `mat5_decode`.
//!
//! Logicals are returned as uint8, which is what `loadmat` and h5py return.
//!
//! Refused with `Unsupported`, naming the class: cell, object, sparse and char arrays, struct
//! arrays with more than one element, and element types that are not numeric. A `miCOMPRESSED`
//! element is accepted only when its declared size is within what deflate can expand from its
//! compressed length (1032:1 plus a constant), which bounds the output allocation.

use super::dtype::DType;
use super::error::{Error, Result};
use super::mat5_convert::mi_size;
use super::mat5_decode::Part;
use super::mat5_matrix::{Matrix, matrix};
use super::mat5_stream::{Bytes, MI_COMPRESSED, MI_MATRIX, tag};
use super::reader::{Attr, Attrs, Layout, Order, shape_attr};
use super::select::{Dim, Selector, out_shape, resolve};
use std::fs::File;
use std::os::unix::fs::FileExt;

const MX_STRUCT: u8 = 2;

/// A located top-level variable and, when it is compressed, the span of its element.
pub struct Found {
    pub m: Matrix,
    pub zlib: Option<(u64, u64)>,
}

/// Calls `each` on every top-level variable in file order until it returns `false`. A
/// compressed element costs an inflate of its header only, since the walk skips it by its
/// declared size.
pub fn walk(file: &File, len: u64, big: bool, mut each: impl FnMut(Found) -> bool) -> Result<()> {
    let mut at = 128u64;
    while at < len {
        let t = tag(&mut Bytes::Plain(file), at, big)?;
        // A compressed element is not padded; a plain one is padded to 8 bytes.
        let next = if t.mi == MI_COMPRESSED && !t.small {
            t.data + t.n
        } else {
            t.end
        };
        if next > len {
            return Err(Error::Value("MAT element overruns the file".into()));
        }
        let found = match t.mi {
            MI_MATRIX if !t.small => Found {
                m: matrix(&mut Bytes::Plain(file), at, big)?,
                zlib: None,
            },
            MI_COMPRESSED if !t.small => {
                let inner = tag(&mut Bytes::zlib(file, t.data, t.n), 0, big)?;
                let bound = t.n.saturating_mul(1032).saturating_add(1024);
                if inner.n > bound {
                    return Err(Error::Value(format!(
                        "compressed MAT element declares {} bytes from {} compressed; \
                         deflate cannot expand that far",
                        inner.n, t.n
                    )));
                }
                Found {
                    m: matrix(&mut Bytes::zlib(file, t.data, t.n), 0, big)?,
                    zlib: Some((t.data, t.n)),
                }
            }
            other => {
                return Err(Error::Value(format!(
                    "MAT top-level element type {other} at {at}"
                )));
            }
        };
        if !each(found) {
            return Ok(());
        }
        at = next;
    }
    Ok(())
}

/// The variable named `want`.
pub fn scan(file: &File, len: u64, big: bool, want: &str) -> Result<Found> {
    let mut seen = Vec::new();
    let mut hit = None;
    walk(file, len, big, |f| {
        if f.m.name == want {
            hit = Some(f);
            return false;
        }
        seen.push(f.m.name);
        true
    })?;
    hit.ok_or_else(|| Error::Key(format!("no variable {want:?}; variables: {seen:?}")))
}

/// The output dtype of a class, or `Unsupported` naming the array kind that is not numeric.
pub fn out_dtype(m: &Matrix) -> Result<DType> {
    let name = &m.name;
    let dt = match m.class {
        6 => DType::F64,
        7 => DType::F32,
        8 => DType::I8,
        9 => DType::U8,
        10 => DType::I16,
        11 => DType::U16,
        12 => DType::I32,
        13 => DType::U32,
        14 => DType::I64,
        15 => DType::U64,
        1 => return Err(Error::Unsupported(format!("MAT cell array {name:?}"))),
        2 => {
            return Err(Error::Unsupported(format!(
                "MAT struct {name:?}: name a field as '{name}/<field>'"
            )));
        }
        3 => return Err(Error::Unsupported(format!("MAT object {name:?}"))),
        4 => return Err(Error::Unsupported(format!("MAT char array {name:?}"))),
        5 => return Err(Error::Unsupported(format!("MAT sparse array {name:?}"))),
        c => {
            return Err(Error::Unsupported(format!(
                "MAT array class {c} for {name:?}"
            )));
        }
    };
    if m.logical && (m.class != 9 || m.complex) {
        return Err(Error::Value(format!(
            "MAT logical flag on class {} for {name:?}",
            m.class
        )));
    }
    if m.logical {
        return Ok(dt);
    }
    if !m.complex {
        return Ok(dt);
    }
    match dt {
        DType::F64 => Ok(DType::C128),
        DType::F32 => Ok(DType::C64),
        _ => Err(Error::Unsupported(format!(
            "MAT complex integer array {name:?}"
        ))),
    }
}

/// A data element's byte count must equal the dims product times its type size.
pub fn check_part(p: &Part, count: u64) -> Result<()> {
    let sz = mi_size(p.mi)
        .ok_or_else(|| Error::Unsupported(format!("MAT data type {} is not numeric", p.mi)))?;
    if count.checked_mul(sz) != Some(p.n) {
        return Err(Error::Value(format!(
            "MAT data is {} bytes; dims give {count} elements of {sz} bytes",
            p.n
        )));
    }
    Ok(())
}

/// A located variable, its selection, and the file it reads from.
pub struct V5 {
    pub file: File,
    pub big: bool,
    pub zlib: Option<(u64, u64)>,
    pub m: Matrix,
    pub out_dt: DType,
    pub dims: Vec<Dim>,
    pub key: String,
}

impl V5 {
    pub fn open(file: File, sel: &Selector) -> Result<V5> {
        let len = file.metadata()?.len();
        let mut head = [0u8; 128];
        file.read_exact_at(&mut head, 0)
            .map_err(|_| Error::Value("MAT v5 header is truncated".into()))?;
        let big = match &head[126..128] {
            b"IM" => false,
            b"MI" => true,
            _ => {
                return Err(Error::Value(
                    "MAT v5 endian indicator is neither IM nor MI".into(),
                ));
            }
        };
        let key = sel
            .key
            .as_deref()
            .filter(|k| !k.is_empty())
            .ok_or_else(|| Error::Value("name a MAT variable: key='var' or 'var/field'".into()))?;
        let mut segs = key.split('/');
        let var = segs.next().unwrap_or_default();
        let mut found = scan(&file, len, big, var)?;
        for f in segs {
            found = descend(&file, found, var, f, big)?;
        }
        let out_dt = out_dtype(&found.m)?;
        let count = found
            .m
            .dims
            .iter()
            .try_fold(1u64, |a, &d| a.checked_mul(d as u64))
            .ok_or_else(|| Error::Value("MAT dims product overflows".into()))?;
        for p in found.m.re.iter().chain(found.m.im.iter()) {
            check_part(p, count)?;
            if found.zlib.is_none() && p.pos.checked_add(p.n).is_none_or(|e| e > len) {
                return Err(Error::Value(
                    "MAT data runs past the end of the file".into(),
                ));
            }
        }
        let dims = resolve(&sel.items, &found.m.dims)?;
        if let Some((k, _)) = dims.iter().enumerate().find(|(_, d)| !d.is_unit()) {
            return Err(Error::Value(format!(
                "axis {k}: only unit-step slices are read natively"
            )));
        }
        Ok(V5 {
            file,
            big,
            zlib: found.zlib,
            m: found.m,
            out_dt,
            dims,
            key: key.to_string(),
        })
    }

    pub fn layout(&self) -> Layout {
        Layout {
            dtype: self.out_dt,
            shape: out_shape(&self.dims),
            order: Order::F,
        }
    }

    pub fn attrs(&self) -> Attrs {
        vec![
            ("source_format".into(), "mat_v5".into()),
            ("key".into(), Attr::Str(self.key.clone())),
            ("matlab_dims".into(), shape_attr(&self.m.dims)),
            ("matlab_class".into(), Attr::Str(self.m.class.to_string())),
        ]
    }
}

/// The field `f` of the 1x1 struct `found`, parsed from the same byte stream.
fn descend(file: &File, found: Found, var: &str, f: &str, big: bool) -> Result<Found> {
    if found.m.class != MX_STRUCT {
        return Err(Error::Value(format!(
            "MAT '{var}' is not a struct; cannot name field {f:?}"
        )));
    }
    if found.m.dims.iter().any(|&d| d != 1) {
        return Err(Error::Unsupported(format!("MAT struct array {var:?}")));
    }
    let pos = found
        .m
        .fields
        .iter()
        .find(|(n, _)| n == f)
        .map(|(_, p)| *p)
        .ok_or_else(|| {
            let names: Vec<&str> = found.m.fields.iter().map(|(n, _)| n.as_str()).collect();
            Error::Key(format!(
                "MAT struct {var:?} has no field {f:?}; fields: {names:?}"
            ))
        })?;
    let mut b = match found.zlib {
        Some((s, l)) => Bytes::zlib(file, s, l),
        None => Bytes::Plain(file),
    };
    Ok(Found {
        m: matrix(&mut b, pos, big)?,
        zlib: found.zlib,
    })
}
