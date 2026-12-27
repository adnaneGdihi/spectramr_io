//! Slice order and the affine of a DICOM volume (PS3.3 C.7.6.2.1.1), in the LPS patient frame.
//!
//! A slice is one file of a series or one frame of a multi-frame file; `dicom_slices.rs` checks
//! that they agree. With positions, slices are ordered by `IPP . n`, `n = row_cos x col_cos`,
//! ascending; InstanceNumber, then file name, then frame number break ties. The gaps along `n` must be uniform (each within
//! 1e-3 of the median), no two slices may coincide (gap < 1e-4 mm) and each IPP step must lie
//! along `n` (in-plane offset <= 1e-3 of the median gap: no gantry tilt). The slice spacing is
//! `(proj_last - proj_first) / (N - 1)`; SliceThickness and SpacingBetweenSlices are not used.
//! A single slice has no gap, so its spacing is SliceThickness (None when absent).
//! Without positions on any slice a series is ordered by InstanceNumber (required, unique)
//! and a multi-frame file keeps its stored order; the affine is then None.
//!
//! The affine maps (row, column, slice) indices of the on-disk volume, whatever the selection:
//! columns `col_cos * PixelSpacing[0]`, `row_cos * PixelSpacing[1]`, `n * spacing`, and the IPP
//! of slice 0. It is LPS, unlike NIfTI's RAS; [`xyz_affine`] is the one change between the two.

use super::dicom::{Error, Header, bad};
use super::dicom_acq::one_acquisition;
use super::dicom_slices::{label, order_by_instance, same_files, same_planes};
use super::dicom_tags::Plane;
use super::geometry::Affine;

type Res<T> = Result<T, Error>;
/// (row, column, slice) spacing in mm; the slice entry is None when no slice spacing is known.
pub type Spacing = (f64, f64, Option<f64>);

#[derive(Clone, Copy, Debug)]
pub struct Slice {
    pub file: usize,
    pub frame: usize,
    pub plane: Plane,
}

pub struct Volume {
    pub slices: Vec<Slice>,
    pub affine: Option<Affine>,
    pub spacing: Option<Spacing>,
}

/// What a volume must state for its voxels to have a place in space, as refusals print it.
pub const PLACE: &str = "position, orientation, pixel spacing or, for one slice, slice thickness";

/// The RAS affine of the (x, y, z) = (column, row, slice) array whose (row, column, slice) voxels
/// `a` places in LPS, and back again: the change is its own inverse.
pub fn xyz_affine(a: &Affine) -> Affine {
    let mut out = [[0.0; 4]; 4];
    for (i, (row, to)) in a.iter().zip(&mut out).enumerate() {
        let swapped = [row[1], row[0], row[2], row[3]];
        // `0.0 - v` negates without writing a zero as -0.
        *to = if i < 2 {
            swapped.map(|v| 0.0 - v)
        } else {
            swapped
        };
    }
    out
}

const GAP_RTOL: f64 = 1e-3;
/// Positions are decimal strings, often written to 3 places: rounding alone moves a gap or an
/// in-plane step of an oblique stack by up to about 2e-3 mm, more than `GAP_RTOL` of a 1 mm gap.
const GAP_ATOL_MM: f64 = 5e-3;
pub(super) const SAME_POS_MM: f64 = 1e-4;

pub(super) fn dot(a: &[f64], b: &[f64]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

/// `row_cos x col_cos` after checking the cosines are unit and orthogonal (to 1e-3).
pub(super) fn normal(iop: &[f64; 6]) -> Res<[f64; 3]> {
    let (r, c) = (&iop[0..3], &iop[3..6]);
    if (dot(r, r) - 1.0).abs() > 1e-3 || (dot(c, c) - 1.0).abs() > 1e-3 || dot(r, c).abs() > 1e-3 {
        return bad(format!(
            "ImageOrientationPatient {iop:?} is not two orthonormal cosines"
        ));
    }
    Ok([
        r[1] * c[2] - r[2] * c[1],
        r[2] * c[0] - r[0] * c[2],
        r[0] * c[1] - r[1] * c[0],
    ])
}

/// Every frame of `files`, in file then frame order.
pub fn all_slices(files: &[Header]) -> Vec<Slice> {
    let of = |(file, h): (usize, &Header)| -> Vec<Slice> {
        let planes = h.planes.iter().enumerate();
        planes
            .map(|(frame, &plane)| Slice { file, frame, plane })
            .collect()
    };
    files.iter().enumerate().flat_map(of).collect()
}

/// Order the slices, check the stack, and derive the affine and spacing. `picked` are the slices
/// of one volume of the files (`dicom_split.rs`); `None` takes every frame as one volume.
pub fn volume(files: &[Header], picked: Option<Vec<Slice>>, series: bool) -> Res<Volume> {
    same_files(files)?;
    let mut slices = match picked {
        Some(s) => s,
        None => {
            for h in files {
                one_acquisition(&h.acqs, h.path())?;
            }
            all_slices(files)
        }
    };
    if slices.is_empty() {
        return bad("no slice to read".into());
    }
    same_planes(files, &slices)?;
    let p0 = slices[0].plane;
    let in_plane = p0.ps.map(|ps| (ps[0], ps[1], None));
    let (Some(iop), Some(_)) = (p0.iop, p0.ipp) else {
        if series && files.len() > 1 {
            order_by_instance(files, &mut slices)?;
        }
        return Ok(Volume {
            slices,
            affine: None,
            spacing: in_plane,
        });
    };
    let n = normal(&iop)?;
    let proj = |s: &Slice| s.plane.ipp.map_or(0.0, |p| dot(&p, &n));
    let key = |s: &Slice| (files[s.file].instance, files[s.file].path(), s.frame);
    slices.sort_by(|a, b| {
        proj(a)
            .total_cmp(&proj(b))
            .then_with(|| key(a).cmp(&key(b)))
    });
    let d_slice = match slices.len() {
        1 => files[0].thickness,
        _ => Some(stack_gap(files, &slices, &n)?),
    };
    let (Some(ps), Some(d)) = (p0.ps, d_slice) else {
        return Ok(Volume {
            slices,
            affine: None,
            spacing: in_plane,
        });
    };
    let (r, c, o) = (
        &iop[0..3],
        &iop[3..6],
        slices[0].plane.ipp.unwrap_or_default(),
    );
    let mut a = [[0.0; 4]; 4];
    for k in 0..3 {
        a[k] = [c[k] * ps[0], r[k] * ps[1], n[k] * d, o[k]];
    }
    a[3][3] = 1.0;
    Ok(Volume {
        slices,
        affine: Some(a),
        spacing: Some((ps[0], ps[1], Some(d))),
    })
}

/// The uniform gap along `n` between consecutive (sorted) slices; anything else raises.
fn stack_gap(files: &[Header], s: &[Slice], n: &[f64; 3]) -> Res<f64> {
    let ipp: Vec<[f64; 3]> = s.iter().map(|t| t.plane.ipp.unwrap_or_default()).collect();
    let proj: Vec<f64> = ipp.iter().map(|p| dot(p, n)).collect();
    let gaps: Vec<f64> = proj.windows(2).map(|w| w[1] - w[0]).collect();
    let pair = |i: usize| format!("{} and {}", label(files, &s[i]), label(files, &s[i + 1]));
    if let Some(i) = gaps.iter().position(|g| !g.is_finite()) {
        return bad(format!("{}: ImagePositionPatient is not finite", pair(i)));
    }
    if let Some(i) = gaps.iter().position(|g| *g < SAME_POS_MM) {
        return bad(format!(
            "{} share a position along the slice normal (gap {} mm); the stack holds several volumes",
            pair(i),
            gaps[i]
        ));
    }
    let mut sorted = gaps.clone();
    sorted.sort_by(f64::total_cmp);
    let med = sorted[sorted.len() / 2];
    let tol = (GAP_RTOL * med).max(GAP_ATOL_MM);
    for (i, g) in gaps.iter().enumerate() {
        if (g - med).abs() > tol {
            return bad(format!(
                "slice gaps are not uniform: {} are {g} mm apart, the median gap is {med} mm \
                 (tolerance {tol} mm)",
                pair(i)
            ));
        }
        let step: Vec<f64> = (0..3)
            .map(|k| ipp[i + 1][k] - ipp[i][k] - g * n[k])
            .collect();
        let off = dot(&step, &step).sqrt();
        if off > tol {
            return bad(format!(
                "the ImagePositionPatient step between {} leaves the slice normal by {off} mm \
                 (gantry tilt or a sheared stack)",
                pair(i)
            ));
        }
    }
    Ok((proj[proj.len() - 1] - proj[0]) / (proj.len() - 1) as f64)
}
