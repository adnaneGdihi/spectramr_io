//! The attributes of a GIFTI `DataArray` the reader needs, validated: dimensions, datatype,
//! encoding, byte order, indexing order and the external file. An unknown value raises.

use super::dtype::DType;
use super::error::{Error, Result};
use super::xml_scan::Attrs;

#[derive(Clone, Copy, PartialEq)]
pub enum Encoding {
    Ascii,
    Base64,
    Base64Gz,
    External,
}

pub struct Spec {
    pub dims: Vec<usize>,
    pub dtype: DType,
    pub encoding: Encoding,
    pub big_endian: bool,
    pub fortran: bool,
    /// The external file and the byte offset in it, for `ExternalFileBinary`.
    pub file: Option<(String, u64)>,
}

pub fn bad<T>(what: String) -> Result<T> {
    Err(Error::Value(format!("GIFTI: {what}")))
}

const TYPES: [(&str, DType); 10] = [
    ("NIFTI_TYPE_UINT8", DType::U8),
    ("NIFTI_TYPE_INT8", DType::I8),
    ("NIFTI_TYPE_INT16", DType::I16),
    ("NIFTI_TYPE_UINT16", DType::U16),
    ("NIFTI_TYPE_INT32", DType::I32),
    ("NIFTI_TYPE_UINT32", DType::U32),
    ("NIFTI_TYPE_INT64", DType::I64),
    ("NIFTI_TYPE_UINT64", DType::U64),
    ("NIFTI_TYPE_FLOAT32", DType::F32),
    ("NIFTI_TYPE_FLOAT64", DType::F64),
];

fn need<'a>(a: &'a Attrs, key: &str) -> Result<&'a str> {
    a.get(key)
        .map_or_else(|| bad(format!("DataArray has no {key}")), Ok)
}

fn number(a: &Attrs, key: &str) -> Result<usize> {
    let v = need(a, key)?;
    v.trim()
        .parse()
        .or_else(|_| bad(format!("{key}=\"{v}\" is not a count")))
}

pub fn spec(a: &Attrs) -> Result<Spec> {
    let n = number(a, "Dimensionality")?;
    let dims = (0..n)
        .map(|i| number(a, &format!("Dim{i}")))
        .collect::<Result<Vec<_>>>()?;
    let name = need(a, "DataType")?;
    let Some(&(_, dtype)) = TYPES.iter().find(|t| t.0 == name) else {
        let known: Vec<_> = TYPES.iter().map(|t| t.0).collect();
        return bad(format!(
            "unsupported DataType {name:?} (supported: {})",
            known.join(", ")
        ));
    };
    let encoding = match need(a, "Encoding")? {
        "ASCII" => Encoding::Ascii,
        "Base64Binary" => Encoding::Base64,
        "GZipBase64Binary" => Encoding::Base64Gz,
        "ExternalFileBinary" => Encoding::External,
        e => return bad(format!("unsupported Encoding {e:?}")),
    };
    let big_endian = match (a.get("Endian"), encoding) {
        (Some("BigEndian"), _) => true,
        (Some("LittleEndian"), _) | (None, Encoding::Ascii) => false,
        (Some(e), _) => return bad(format!("unsupported Endian {e:?}")),
        (None, _) => return bad("DataArray has no Endian".into()),
    };
    let fortran = match need(a, "ArrayIndexingOrder")? {
        "RowMajorOrder" => false,
        "ColumnMajorOrder" => true,
        o => return bad(format!("unsupported ArrayIndexingOrder {o:?}")),
    };
    let file = if encoding == Encoding::External {
        let off = a.get("ExternalFileOffset").map_or("", str::trim);
        let off: u64 = if off.is_empty() {
            0
        } else {
            off.parse()
                .or_else(|_| bad("ExternalFileOffset is not a count".into()))?
        };
        Some((need(a, "ExternalFileName")?.to_owned(), off))
    } else {
        None
    };
    Ok(Spec {
        dims,
        dtype,
        encoding,
        big_endian,
        fortran,
        file,
    })
}
