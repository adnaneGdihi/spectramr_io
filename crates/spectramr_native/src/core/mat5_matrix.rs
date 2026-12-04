//! The header of one MAT v5 matrix: its class, flags, dims and name, the located numeric parts,
//! and a struct's field table. Data is never read here; `mat5_decode` reads it. Positions are
//! logical in the `Bytes` the header is read from.

use super::error::{Error, Result};
use super::mat5_decode::Part;
use super::mat5_stream::{Bytes, MI_MATRIX, Tag, inside, tag, word};

const MX_STRUCT: u8 = 2;
const MX_NUMERIC: std::ops::RangeInclusive<u8> = 6..=15;

/// One matrix's parsed header. Numeric data is located, not read; struct fields are listed.
pub struct Matrix {
    pub name: String,
    pub class: u8,
    pub complex: bool,
    pub logical: bool,
    pub dims: Vec<usize>,
    pub re: Option<Part>,
    pub im: Option<Part>,
    /// Struct fields: name and the logical position of the field's `miMATRIX` element.
    pub fields: Vec<(String, u64)>,
}

impl Part {
    fn of(t: &Tag) -> Part {
        Part {
            mi: t.mi,
            pos: t.data,
            n: t.n,
            inline: t.small.then_some(t.inline),
        }
    }
}

pub(super) fn sub(b: &mut Bytes, at: u64, big: bool, stop: u64) -> Result<Tag> {
    let t = tag(b, at, big)?;
    inside(&t, stop)?;
    Ok(t)
}

/// Flags, dims, a variable name or a struct's field-name table: 16 MiB is 250,000 fields.
const HEADER_FIELD_MAX: u64 = 16 << 20;

/// The data bytes of `t`: inline for a small element, else read from its position.
pub(super) fn read_vec(b: &mut Bytes, t: &Tag) -> Result<Vec<u8>> {
    if t.small {
        return Ok(t.inline[..t.n as usize].to_vec());
    }
    // Only headers come through here (flags, dims, names); a compressed element may declare
    // any length for them.
    if t.n > HEADER_FIELD_MAX {
        return Err(Error::Value(format!(
            "MAT header field of {} bytes (limit {HEADER_FIELD_MAX})",
            t.n
        )));
    }
    let mut v = vec![0u8; t.n as usize];
    b.read(t.data, &mut v)?;
    Ok(v)
}

/// The matrix whose `miMATRIX` tag is at `at`; positions are logical in `b`.
pub fn matrix(b: &mut Bytes, at: u64, big: bool) -> Result<Matrix> {
    let t = tag(b, at, big)?;
    if t.small || t.mi != MI_MATRIX {
        return Err(Error::Value(format!(
            "expected a MAT matrix at {at}, found type {}",
            t.mi
        )));
    }
    let stop = t.data + t.n;
    let f = sub(b, t.data, big, stop)?;
    if f.mi != 6 || f.n != 8 {
        return Err(Error::Value("MAT array flags are malformed".into()));
    }
    let w = read_vec(b, &f)?;
    let flags = word(&w[..4], big);
    let d = sub(b, f.end, big, stop)?;
    if d.mi != 5 || d.n == 0 || d.n % 4 != 0 {
        return Err(Error::Value(
            "MAT dimensions must be a non-empty miINT32 list".into(),
        ));
    }
    let mut dims = Vec::new();
    for c in read_vec(b, &d)?.as_chunks::<4>().0 {
        let v = word(c, big) as i32;
        if v < 0 {
            return Err(Error::Value(format!("MAT dimension {v} is negative")));
        }
        dims.push(v as usize);
    }
    let nm = sub(b, d.end, big, stop)?;
    let name = String::from_utf8_lossy(&read_vec(b, &nm)?).into_owned();
    let mut m = Matrix {
        name,
        class: (flags & 0xFF) as u8,
        complex: (flags >> 8) & 0x08 != 0,
        logical: (flags >> 8) & 0x02 != 0,
        dims,
        re: None,
        im: None,
        fields: Vec::new(),
    };
    let p = nm.end;
    match m.class {
        c if MX_NUMERIC.contains(&c) => {
            let re = sub(b, p, big, stop)?;
            m.re = Some(Part::of(&re));
            if m.complex {
                let im = sub(b, re.end, big, stop)?;
                m.im = Some(Part::of(&im));
            }
        }
        MX_STRUCT => struct_fields(b, &mut m, p, big, stop)?,
        _ => {}
    }
    Ok(m)
}

/// The field-name table and the field matrices of a struct, from the element at `p`.
fn struct_fields(b: &mut Bytes, m: &mut Matrix, p: u64, big: bool, stop: u64) -> Result<()> {
    let nl = sub(b, p, big, stop)?;
    if nl.mi != 5 || nl.n != 4 {
        return Err(Error::Value(
            "MAT struct field-name length is malformed".into(),
        ));
    }
    let w = read_vec(b, &nl)?;
    let namelen = word(&w, big) as usize;
    let nn = sub(b, nl.end, big, stop)?;
    let names = read_vec(b, &nn)?;
    let mut p = nn.end;
    // A struct array with no element stores the names and no field matrix.
    if namelen == 0 || m.dims.contains(&0) {
        return Ok(());
    }
    if names.len() % namelen != 0 {
        return Err(Error::Value(
            "MAT struct field names do not divide evenly".into(),
        ));
    }
    for (k, name) in names.chunks_exact(namelen).enumerate() {
        let fm = sub(b, p, big, stop)?;
        if fm.mi != MI_MATRIX || fm.small {
            return Err(Error::Value(format!(
                "MAT struct field {k} is not a matrix"
            )));
        }
        let end = name.iter().position(|&c| c == 0).unwrap_or(name.len());
        let text = String::from_utf8_lossy(&name[..end]).into_owned();
        m.fields.push((text, p));
        p = fm.end;
    }
    Ok(())
}
