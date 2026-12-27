//! Header attributes beyond the affine and scaling, read as nibabel's accessors return them after
//! load: intent, `xyzt_units`, `dim_info`, slice timing, TR (`pixdim[4]`), the raw form codes and
//! the extension list. An `xyzt_units` code outside NIfTI's table is reported as its integer: the
//! read does not fail on it, and nibabel's own accessor is the only one that raises.

use super::nifti::Header;
use super::reader::{Attr, Attrs};

const UNITS: [(i64, &str); 10] = [
    (0, "unknown"),
    (1, "meter"),
    (2, "mm"),
    (3, "micron"),
    (8, "sec"),
    (16, "msec"),
    (24, "usec"),
    (32, "hz"),
    (40, "ppm"),
    (48, "rads"),
];

fn label(code: i64) -> Option<&'static str> {
    UNITS.iter().find(|u| u.0 == code).map(|u| u.1)
}

/// `(spatial, time)` of an `xyzt_units` byte: spatial in the low 3 bits, time in the rest. A code
/// outside the table is carried as its integer.
fn units(raw: i64) -> Attr {
    let spatial = raw.rem_euclid(8);
    let name = |code: i64| label(code).map_or(Attr::Int(code), Attr::from);
    Attr::Tuple(vec![name(spatial), name(raw - spatial)])
}

/// `dim_info` bits: frequency, phase and slice axes, each `None` or the 0-based axis.
fn dim_info(bits: u8) -> Attr {
    let axis = |shift: u8| match (bits >> shift) & 3 {
        0 => Attr::None,
        n => Attr::Int(i64::from(n) - 1),
    };
    Attr::Tuple(vec![axis(0), axis(2), axis(4)])
}

/// The extra attributes of an opened header, keyed as the reader's other attributes are.
pub fn header_attrs(h: &Header, extensions: &[(i64, i64)]) -> Attrs {
    let tr = if h.dims.len() >= 4 {
        Attr::Float(h.pixdim[4])
    } else {
        Attr::None
    };
    let exts = extensions
        .iter()
        .map(|&(code, size)| Attr::Tuple(vec![Attr::Int(code), Attr::Int(size)]))
        .collect();
    vec![
        ("intent_code".into(), Attr::Int(h.intent_code)),
        ("intent_name".into(), Attr::Str(h.intent_name.clone())),
        ("xyzt_units".into(), units(h.xyzt_units)),
        ("dim_info".into(), dim_info(h.dim_info)),
        ("slice_code".into(), Attr::Int(h.slice_code)),
        ("slice_duration".into(), Attr::Float(h.slice_duration)),
        ("slice_start".into(), Attr::Int(h.slice_start)),
        ("slice_end".into(), Attr::Int(h.slice_end)),
        ("tr".into(), tr),
        ("qform_code".into(), Attr::Int(h.qform_raw)),
        ("sform_code".into(), Attr::Int(h.sform_raw)),
        ("extensions".into(), Attr::List(exts)),
    ]
}
