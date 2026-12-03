//! NIfTI-1/2 header parsing with nibabel's load-time semantics, so the reader is bit-identical to
//! `data/readers/nifti.py`: the header fixes nibabel applies on load (pixdim 0 -> 1 and |pixdim|
//! for axes 1-3, qfac not +-1 -> 1, unknown form codes -> 0), its slope/intercept rules and its
//! `get_best_affine` (sform, else qform, else the Analyze base affine with x flipped).
//! The affine is in `nifti_affine.rs`, voxel decoding in `nifti_data.rs`, Python in `nifti_py.rs`.

use std::fmt;

#[derive(Debug)]
pub enum NiftiError {
    Io(std::io::Error),
    /// The file is not a NIfTI this reader supports, or its header is inconsistent.
    Format(String),
    /// The selector names a slice outside the volume.
    Index(String),
}

impl fmt::Display for NiftiError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(e) => write!(f, "{e}"),
            Self::Format(m) | Self::Index(m) => f.write_str(m),
        }
    }
}

impl From<std::io::Error> for NiftiError {
    fn from(e: std::io::Error) -> Self {
        Self::Io(e)
    }
}

pub type Result<T> = std::result::Result<T, NiftiError>;

pub fn fmt_err<T>(msg: impl Into<String>) -> Result<T> {
    Err(NiftiError::Format(msg.into()))
}

/// Stored voxel types the reader decodes; every other NIfTI datatype code raises.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DType {
    U8,
    I8,
    I16,
    U16,
    I32,
    U32,
    I64,
    U64,
    F32,
    F64,
}

/// `(datatype code, dtype, bytes, numpy name)`: the one table the three lookups read.
const DTYPES: [(i16, DType, usize, &str); 10] = [
    (2, DType::U8, 1, "uint8"),
    (4, DType::I16, 2, "int16"),
    (8, DType::I32, 4, "int32"),
    (16, DType::F32, 4, "float32"),
    (64, DType::F64, 8, "float64"),
    (256, DType::I8, 1, "int8"),
    (512, DType::U16, 2, "uint16"),
    (768, DType::U32, 4, "uint32"),
    (1024, DType::I64, 8, "int64"),
    (1280, DType::U64, 8, "uint64"),
];

impl DType {
    pub fn from_code(code: i16) -> Result<Self> {
        match DTYPES.iter().find(|r| r.0 == code) {
            Some(r) => Ok(r.1),
            None => fmt_err(format!(
                "unsupported NIfTI datatype code {code} (supported: 2 uint8, 4 int16, 8 int32, \
                 16 float32, 64 float64, 256 int8, 512 uint16, 768 uint32, 1024 int64, 1280 uint64)"
            )),
        }
    }

    fn row(self) -> &'static (i16, DType, usize, &'static str) {
        DTYPES
            .iter()
            .find(|r| r.1 == self)
            .expect("every DType is in DTYPES")
    }

    pub fn size(self) -> usize {
        self.row().2
    }

    /// The numpy name, without byte order (the array is always returned native-endian).
    pub fn name(self) -> &'static str {
        self.row().3
    }
}

/// The header fields the reader uses, widened to f64 (exact for NIfTI-1's float32 fields).
#[derive(Clone, Debug)]
pub struct Header {
    pub version: u8,
    pub big_endian: bool,
    pub dims: Vec<usize>,
    pub dtype: DType,
    /// After nibabel's load-time fixes (`_chk_pixdims`, `_chk_qfac`).
    pub pixdim: [f64; 8],
    pub vox_offset: u64,
    pub scl_slope: f64,
    pub scl_inter: f64,
    pub qform_code: i64,
    pub sform_code: i64,
    pub quatern: [f64; 3],
    pub qoffset: [f64; 3],
    pub srow: [[f64; 4]; 3],
}

struct Fields<'a> {
    b: &'a [u8],
    be: bool,
}

impl Fields<'_> {
    fn arr<const N: usize>(&self, at: usize) -> [u8; N] {
        let mut a: [u8; N] = self.b[at..at + N].try_into().unwrap();
        if self.be {
            a.reverse();
        }
        a
    }
    fn i16(&self, at: usize) -> i64 {
        i16::from_le_bytes(self.arr(at)) as i64
    }
    fn i32(&self, at: usize) -> i64 {
        i32::from_le_bytes(self.arr(at)) as i64
    }
    fn i64(&self, at: usize) -> i64 {
        i64::from_le_bytes(self.arr(at))
    }
    fn f32(&self, at: usize) -> f64 {
        f32::from_le_bytes(self.arr(at)) as f64
    }
    fn f64(&self, at: usize) -> f64 {
        f64::from_le_bytes(self.arr(at))
    }
}

/// NIfTI-1 (348 bytes, float32 fields) or NIfTI-2 (540 bytes, float64/int64 fields).
struct Layout {
    version: u8,
    /// Stride of the float arrays (pixdim, quatern, srow).
    wide: usize,
    // dim, datatype, pixdim, vox_offset, scl_slope, scl_inter, qform_code, sform_code,
    // quatern_b, qoffset_x, srow_x
    at: [usize; 11],
}

const NIFTI1: Layout = Layout {
    version: 1,
    wide: 4,
    at: [40, 70, 76, 108, 112, 116, 252, 254, 256, 268, 280],
};
const NIFTI2: Layout = Layout {
    version: 2,
    wide: 8,
    at: [16, 12, 104, 168, 176, 184, 344, 348, 352, 376, 400],
};

/// Whether `head` holds enough bytes to parse; `None` until the size is known.
pub fn header_len(head: &[u8]) -> Option<usize> {
    let n = head.get(..4)?;
    let le = i32::from_le_bytes(n.try_into().unwrap());
    let be = i32::from_be_bytes(n.try_into().unwrap());
    Some(if le == 540 || be == 540 { 540 } else { 348 })
}

pub fn parse_header(b: &[u8]) -> Result<Header> {
    let size =
        header_len(b).ok_or_else(|| NiftiError::Format("file shorter than 4 bytes".into()))?;
    if b.len() < size {
        return fmt_err(format!("file ends inside the {size}-byte NIfTI header"));
    }
    let sizeof = i32::from_le_bytes(b[..4].try_into().unwrap());
    let be = sizeof != 348 && sizeof != 540;
    let f = Fields { b, be };
    let (l, magic) = match f.i32(0) {
        348 => (&NIFTI1, &b[344..348]),
        540 => (&NIFTI2, &b[4..8]),
        n => {
            return fmt_err(format!(
                "not NIfTI: sizeof_hdr is {n} (expected 348 or 540)"
            ));
        }
    };
    let v = l.version;
    if magic != [b'n', b'+', b'0' + v, 0] {
        return fmt_err(if magic == [b'n', b'i', b'0' + v, 0] {
            format!("NIfTI-{v} header/image pairs (.hdr/.img) are not supported")
        } else {
            format!("not a single-file NIfTI-{v}: magic {magic:?}")
        });
    }
    let int = |k: usize, i: usize| match v {
        1 => f.i16(l.at[k] + i * 2),
        _ => f.i64(l.at[k] + i * 8),
    };
    let float = |k: usize, i: usize| match v {
        1 => f.f32(l.at[k] + i * l.wide),
        _ => f.f64(l.at[k] + i * l.wide),
    };
    let ndim = int(0, 0);
    if !(1..=7).contains(&ndim) {
        return fmt_err(format!("dim[0] = {ndim}, expected 1..7"));
    }
    let mut dims = Vec::with_capacity(ndim as usize);
    for i in 1..=ndim as usize {
        let d = int(0, i);
        dims.push(usize::try_from(d).map_err(|_| NiftiError::Format(format!("dim[{i}] = {d}")))?);
    }
    let dtype = DType::from_code(f.i16(l.at[1]) as i16)?;
    let mut pixdim = [0.0; 8];
    for (i, p) in pixdim.iter_mut().enumerate() {
        *p = float(2, i);
    }
    for p in &mut pixdim[1..4] {
        *p = if *p == 0.0 { 1.0 } else { p.abs() };
    }
    if pixdim[0] != 1.0 && pixdim[0] != -1.0 {
        pixdim[0] = 1.0;
    }
    let raw_offset = float_or_int_offset(&f, l);
    let min_offset = size as u64 + 4;
    if raw_offset < min_offset {
        return fmt_err(format!(
            "vox_offset {raw_offset} is inside the header (single-file NIfTI-{v} needs >= {min_offset})"
        ));
    }
    let code = |k: usize| {
        let c = if v == 1 {
            f.i16(l.at[k])
        } else {
            f.i32(l.at[k])
        };
        if (0..=5).contains(&c) { c } else { 0 }
    };
    let mut srow = [[0.0; 4]; 3];
    for (r, row) in srow.iter_mut().enumerate() {
        for (c, x) in row.iter_mut().enumerate() {
            *x = float(10, r * 4 + c);
        }
    }
    Ok(Header {
        version: v,
        big_endian: be,
        dims,
        dtype,
        pixdim,
        vox_offset: raw_offset,
        scl_slope: float(4, 0),
        scl_inter: float(5, 0),
        qform_code: code(6),
        sform_code: code(7),
        quatern: [float(8, 0), float(8, 1), float(8, 2)],
        qoffset: [float(9, 0), float(9, 1), float(9, 2)],
        srow,
    })
}

fn float_or_int_offset(f: &Fields, l: &Layout) -> u64 {
    if l.version == 1 {
        let o = f.f32(l.at[3]);
        if o.is_finite() && o > 0.0 {
            o as u64
        } else {
            0
        }
    } else {
        f.i64(l.at[3]).max(0) as u64
    }
}

#[cfg(test)]
#[path = "nifti_tests.rs"]
mod tests;
