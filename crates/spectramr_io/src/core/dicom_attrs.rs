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
        // A lone tag is applied with the other at its identity, so these are the applied values.
        (
            "scaling_applied".into(),
            ((slope, inter) != (1.0, 0.0)).into(),
        ),
        ("series_instance_uid".into(), r.series_uid.as_str().into()),
        ("photometric".into(), r.photometric.as_deref().into()),
    ];
    out.push(("acquisition".into(), Attr::Dict(r.acq.attrs())));
    out
}
