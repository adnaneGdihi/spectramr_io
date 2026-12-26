//! The attrs of a DICOM read: the facade's keys, the LPS frame the affine is in, the
//! photometric interpretation and the MR acquisition parameters (None when absent).

use super::dicom::Kind;
use super::dicom_plan::Plan;
use super::reader::{Attr, Attrs, f64_array, shape_attr};

fn dtype_str(Kind(size, signed): Kind, big: bool) -> String {
    let order = if big { '>' } else { '<' };
    format!("{order}{}{size}", if signed { 'i' } else { 'u' })
}

pub fn attrs(p: &Plan) -> Attrs {
    let r = &p.files[p.reference.file];
    let resc = p.reference.plane.rescale;
    let (slope, inter) = resc.unwrap_or((1.0, 0.0));
    let affine = p
        .affine
        .map(|a| f64_array(&[4, 4], a.into_iter().flatten()));
    let spacing = p
        .spacing
        .map(|(row, col, slice)| Attr::Tuple(vec![row.into(), col.into(), slice.into()]));
    let mut out: Attrs = vec![
        ("source_format".into(), "dicom".into()),
        ("shape_on_disk".into(), shape_attr(&p.shape_on_disk)),
        (
            "disk_dtype".into(),
            Attr::Dtype(dtype_str(r.kind(), r.big_endian())),
        ),
        ("affine".into(), affine.unwrap_or(Attr::None)),
        // The affine maps (row, column, slice) to DICOM patient coordinates: LPS, not RAS.
        ("frame".into(), "LPS".into()),
        ("spacing".into(), spacing.unwrap_or(Attr::None)),
        ("scl_slope".into(), slope.into()),
        ("scl_inter".into(), inter.into()),
        // A lone tag is applied with the other at its identity. With `rescale=False` these are
        // the declared values of the reference slice and nothing is applied.
        (
            "scaling_applied".into(),
            (p.rescale && (slope, inter) != (1.0, 0.0)).into(),
        ),
        ("series_instance_uid".into(), r.series_uid.as_str().into()),
        ("photometric".into(), r.photometric.as_deref().into()),
    ];
    out.push((
        "acquisition".into(),
        Attr::Dict(r.acq(p.reference.frame).attrs()),
    ));
    if !p.volume.is_empty() {
        out.push(("volume".into(), Attr::Dict(p.volume.clone())));
    }
    if !p.rescale {
        out.extend(declared(p));
    }
    out
}

/// `rescale=False` reads only: the knob and every picked slice's declared (slope, intercept).
fn declared(p: &Plan) -> Attrs {
    let per = |f: fn((f64, f64)) -> f64| {
        let v = p
            .picked
            .iter()
            .map(|s| f(s.plane.rescale.unwrap_or((1.0, 0.0))));
        f64_array(&[p.picked.len()], v)
    };
    vec![
        ("rescale".into(), false.into()),
        ("scl_slopes".into(), per(|r| r.0)),
        ("scl_inters".into(), per(|r| r.1)),
    ]
}
