//! NIfTI-1/2 header parsing with nibabel's load-time semantics, so the reader is bit-identical to
//! `data/readers/nifti.py`: the header fixes nibabel applies on load (pixdim 0 -> 1 and |pixdim|
//! for axes 1-3, qfac not +-1 -> 1, unknown form codes -> 0), its slope/intercept rules and its
//! `get_best_affine` (sform, else qform, else the Analyze base affine with x flipped).
//! The affine is in `nifti_affine.rs`, voxel decoding in `nifti_data.rs`, the `Reader` in `nifti_data.rs`.

pub use super::dtype::DType;
pub use super::error::{Error, Result};

pub fn fmt_err<T>(msg: impl Into<String>) -> Result<T> {
    Err(Error::Value(msg.into()))
}

/// NIfTI datatype code and `NIFTI_TYPE_*` name (GIFTI spells it so) to stored voxel type.
pub const DTYPES: [(i16, &str, DType); 12] = [
    (2, "NIFTI_TYPE_UINT8", DType::U8),
    (4, "NIFTI_TYPE_INT16", DType::I16),
    (8, "NIFTI_TYPE_INT32", DType::I32),
    (16, "NIFTI_TYPE_FLOAT32", DType::F32),
    (32, "NIFTI_TYPE_COMPLEX64", DType::C64),
    (64, "NIFTI_TYPE_FLOAT64", DType::F64),
    (256, "NIFTI_TYPE_INT8", DType::I8),
    (512, "NIFTI_TYPE_UINT16", DType::U16),
    (768, "NIFTI_TYPE_UINT32", DType::U32),
    (1024, "NIFTI_TYPE_INT64", DType::I64),
    (1280, "NIFTI_TYPE_UINT64", DType::U64),
    (1792, "NIFTI_TYPE_COMPLEX128", DType::C128),
];

/// NIfTI's complex256 (2048): numpy has no complex256 array, so it is refused by name.
const COMPLEX256: i16 = 2048;

/// The NIfTI datatype code of `dtype`, the inverse of [`dtype_from_code`].
pub fn code_of(dtype: DType) -> Option<i16> {
    DTYPES.iter().find(|r| r.2 == dtype).map(|r| r.0)
}

/// The real stored type named `name`; complex and unknown names are `None`.
pub fn real_dtype_named(name: &str) -> Option<DType> {
    DTYPES
        .iter()
        .find(|r| r.1 == name)
        .map(|r| r.2)
        .filter(|d| !d.is_complex())
}

pub fn dtype_from_code(code: i16) -> Result<DType> {
    if code == COMPLEX256 {
        return fmt_err("NIfTI datatype 2048 is complex256, which numpy cannot represent");
    }
    match DTYPES.iter().find(|r| r.0 == code) {
        Some(r) => Ok(r.2),
        None => fmt_err(format!(
            "unsupported NIfTI datatype code {code} (supported: 2 uint8, 4 int16, 8 int32, \
             16 float32, 32 complex64, 64 float64, 256 int8, 512 uint16, 768 uint32, \
             1024 int64, 1280 uint64, 1792 complex128)"
        )),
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
    /// The raw form codes as stored (`qform_code`/`sform_code` above are clamped for the affine).
    pub qform_raw: i64,
    pub sform_raw: i64,
    pub intent_code: i64,
    /// Up to the first NUL, Latin-1, as nibabel's `get_intent` reads it.
    pub intent_name: String,
    pub slice_code: i64,
    pub slice_duration: f64,
    pub slice_start: i64,
    pub slice_end: i64,
    pub xyzt_units: i64,
    pub dim_info: u8,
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
    fn u8(&self, at: usize) -> u8 {
        self.b[at]
    }
    /// `n` bytes at `at` up to the first NUL, as Latin-1 characters.
    fn name(&self, at: usize, n: usize) -> String {
        self.b[at..at + n]
            .iter()
            .take_while(|&&c| c != 0)
            .map(|&c| char::from(c))
            .collect()
    }
}

/// NIfTI-1 (348 bytes, float32 fields) or NIfTI-2 (540 bytes, float64/int64 fields).
pub(super) struct Layout {
    version: u8,
    /// Stride of the float arrays (pixdim, quatern, srow).
    wide: usize,
    // dim, datatype, pixdim, vox_offset, scl_slope, scl_inter, qform_code, sform_code,
    // quatern_b, qoffset_x, srow_x
    pub(super) at: [usize; 11],
    // intent_code, intent_name, slice_code, slice_duration, xyzt_units, dim_info
    pub(super) misc: [usize; 6],
    // slice_start, slice_end
    slice_range: [usize; 2],
}

/// Offset of NIfTI-1's `magic` (`n+1\0` single file); `nifti_writer.rs` writes the same layout.
pub(super) const MAGIC1: usize = 344;

pub(super) const NIFTI1: Layout = Layout {
    version: 1,
    wide: 4,
    at: [40, 70, 76, 108, 112, 116, 252, 254, 256, 268, 280],
    misc: [68, 328, 122, 132, 123, 39],
    slice_range: [74, 120],
};
const NIFTI2: Layout = Layout {
    version: 2,
    wide: 8,
    at: [16, 12, 104, 168, 176, 184, 344, 348, 352, 376, 400],
    misc: [504, 508, 496, 208, 500, 524],
    slice_range: [224, 232],
};

/// Whether `head` holds enough bytes to parse; `None` until the size is known.
pub fn header_len(head: &[u8]) -> Option<usize> {
    let n = head.get(..4)?;
    let le = i32::from_le_bytes(n.try_into().unwrap());
    let be = i32::from_be_bytes(n.try_into().unwrap());
    Some(if le == 540 || be == 540 { 540 } else { 348 })
}

pub fn parse_header(b: &[u8]) -> Result<Header> {
    parse(b, false)
}

/// The `.hdr` of a NIfTI pair (magic `ni1`/`ni2`); its voxels live in the `.img`.
pub fn parse_pair_header(b: &[u8]) -> Result<Header> {
    parse(b, true)
}

fn raw_int(f: &Fields, version: u8, at: usize) -> i64 {
    if version == 1 { f.i16(at) } else { f.i64(at) }
}

fn parse(b: &[u8], pair: bool) -> Result<Header> {
    let size = header_len(b).ok_or_else(|| Error::Value("file shorter than 4 bytes".into()))?;
    if b.len() < size {
        return fmt_err(format!("file ends inside the {size}-byte NIfTI header"));
    }
    let sizeof = i32::from_le_bytes(b[..4].try_into().unwrap());
    let be = sizeof != 348 && sizeof != 540;
    let f = Fields { b, be };
    let (l, magic) = match f.i32(0) {
        348 => (&NIFTI1, &b[MAGIC1..MAGIC1 + 4]),
        540 => (&NIFTI2, &b[4..8]),
        n => {
            return fmt_err(format!(
                "not NIfTI: sizeof_hdr is {n} (expected 348 or 540)"
            ));
        }
    };
    let v = l.version;
    if pair && magic != [b'n', b'i', b'0' + v, 0] {
        return fmt_err(format!("not a NIfTI-{v} pair header: magic {magic:?}"));
    }
    if !pair && magic != [b'n', b'+', b'0' + v, 0] {
        return fmt_err(if magic == [b'n', b'i', b'0' + v, 0] {
            format!(
                "NIfTI-{v} header/image pairs are read from their .hdr or .img path; this single-file name carries the pair magic"
            )
        } else {
            format!("not a single-file NIfTI-{v}: magic {magic:?}")
        });
    }
    // NIfTI-2's EOL check (bytes 8..12) catches newline conversion; nibabel refuses the same bytes.
    if v == 2 && b[8..12] != [13, 10, 26, 10] && b[8..12] != [0; 4] {
        return fmt_err(format!(
            "NIfTI-2 EOL check {:?} is neither 0D 0A 1A 0A nor zero: the file was corrupted by newline conversion",
            &b[8..12]
        ));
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
        dims.push(usize::try_from(d).map_err(|_| Error::Value(format!("dim[{i}] = {d}")))?);
    }
    let dtype = dtype_from_code(f.i16(l.at[1]) as i16)?;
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
    if !pair && raw_offset < min_offset {
        return fmt_err(format!(
            "vox_offset {raw_offset} is inside the header (single-file NIfTI-{v} needs >= {min_offset})"
        ));
    }
    let raw = |k: usize| {
        if v == 1 {
            f.i16(l.at[k])
        } else {
            f.i32(l.at[k])
        }
    };
    let code = |k: usize| {
        let c = raw(k);
        if (0..=5).contains(&c) { c } else { 0 }
    };
    let m = l.misc;
    let (intent_code, slice_code, xyzt_units, slice_duration) = if v == 1 {
        (
            f.i16(m[0]),
            i64::from(f.u8(m[2])),
            i64::from(f.u8(m[4])),
            f.f32(m[3]),
        )
    } else {
        (f.i32(m[0]), f.i32(m[2]), f.i32(m[4]), f.f64(m[3]))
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
        qform_raw: raw(6),
        sform_raw: raw(7),
        intent_code,
        intent_name: f.name(m[1], 16),
        slice_code,
        slice_duration,
        slice_start: raw_int(&f, v, l.slice_range[0]),
        slice_end: raw_int(&f, v, l.slice_range[1]),
        xyzt_units,
        dim_info: f.u8(m[5]),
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
