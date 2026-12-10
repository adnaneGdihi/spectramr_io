//! What `IsmrmrdKspaceDataset` reads off the XML header with `ismrmrd_xml`'s scanner, all from the
//! FIRST `<encoding>`: the encoded matrix (the owner's image-size fallback), the reconSpace matrix
//! and field of view (the `reconspace` size and trajectory scale), and which trajectory columns
//! hold kx and ky (`trajectoryDescription`'s `kBasisType`). An unparsable header or number raises.

use super::error::{Error, Result};
use super::ismrmrd_xml::{Header, Leaf, leaves};

/// The `kBasisType` whose columns are `(kx, ky[, kz])` in the slice's own geometry.
pub const SLICE_GEOMETRY: &str = "RotatedToSubjectSliceGeometry";
/// The `kBasisType` of a field-camera expansion: the columns are the masked `kBasisLabels`.
pub const HARMONICS: &str = "sphericalHarmonicsAndSecondOrderSymmetricGradientConcomitant";

fn first<'a>(leaves: &'a [Leaf], path: &str) -> Option<&'a Leaf> {
    let p = format!("ismrmrdHeader/encoding/{path}");
    leaves.iter().find(|(q, _, e)| *e == 1 && *q == p)
}

/// `[x, y, z]` of `<space>/<what>` in the first encoding, an absent axis 0; `None` when all are.
fn axes<T: std::str::FromStr + Default + Copy>(
    leaves: &[Leaf],
    space: &str,
) -> Result<Option<[T; 3]>> {
    let at = |ax: &str| first(leaves, &format!("{space}/{ax}"));
    if ["x", "y", "z"].iter().all(|ax| at(ax).is_none()) {
        return Ok(None);
    }
    let mut v = [T::default(); 3];
    for (slot, ax) in v.iter_mut().zip(["x", "y", "z"]) {
        if let Some((p, t, _)) = at(ax) {
            *slot = Header::num(p, t)?;
        }
    }
    Ok(Some(v))
}

/// `IsmrmrdStrategy._parse_header`'s `encoded_matrix`: `[x, y, z]` of the FIRST `<encoding>`'s
/// `encodedSpace/matrixSize`, an absent axis read as 0; `None` when that encoding has none.
pub fn first_encoded_matrix(xml: &str) -> Result<Option<[i64; 3]>> {
    axes(&leaves(xml)?, "encodedSpace/matrixSize")
}

/// The first encoding's reconSpace: the `(x, y)` matrix and the field of view in mm.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ReconSpace {
    pub matrix: (i64, i64),
    pub fov_mm: [f64; 2],
}

impl ReconSpace {
    /// The voxel spacing `FOV / N` per axis, in metres: the scale of a trajectory in rad/m.
    pub fn spacing_m(&self) -> [f64; 2] {
        [
            self.fov_mm[0] / self.matrix.0 as f64 / 1000.0,
            self.fov_mm[1] / self.matrix.1 as f64 / 1000.0,
        ]
    }
}

/// The first encoding's reconSpace, `None` when it declares no matrix and no field of view; one
/// of the two without the other, or a non-positive x or y, is refused.
pub fn first_recon_space(xml: &str) -> Result<Option<ReconSpace>> {
    let leaves = leaves(xml)?;
    let m = axes::<i64>(&leaves, "reconSpace/matrixSize")?;
    let f = axes::<f64>(&leaves, "reconSpace/fieldOfView_mm")?;
    match (m, f) {
        (None, None) => Ok(None),
        (Some([nx, ny, _]), Some([fx, fy, _])) if nx > 0 && ny > 0 && fx > 0.0 && fy > 0.0 => {
            Ok(Some(ReconSpace {
                matrix: (nx, ny),
                fov_mm: [fx, fy],
            }))
        }
        (m, f) => Err(Error::Value(format!(
            "ISMRMRD XML header: reconSpace matrixSize {m:?} and fieldOfView_mm {f:?} must both \
             give a positive x and y"
        ))),
    }
}

/// The first encoding's `trajectoryDescription/userParameterString` `(name, value)` pairs.
fn trajectory_strings(leaves: &[Leaf]) -> Vec<(&str, &str)> {
    let of = |k: &'static str| -> Vec<&str> {
        let path = format!("ismrmrdHeader/encoding/trajectoryDescription/userParameterString/{k}");
        leaves
            .iter()
            .filter(|(p, _, e)| *e == 1 && *p == path)
            .map(|(_, t, _)| t.as_str())
            .collect()
    };
    of("name").into_iter().zip(of("value")).collect()
}

fn list(v: &str) -> Vec<&str> {
    v.split(',').map(str::trim).collect()
}

/// The columns of the labels `X` and `Y` among the `kBasisLabels` that `kBasisMask` keeps.
fn harmonic_columns(labels: Option<&str>, mask: Option<&str>, td: usize) -> Result<[usize; 2]> {
    let bad = |why: String| Error::Value(format!("ISMRMRD kBasisType {HARMONICS:?}: {why}"));
    let labels = list(labels.ok_or_else(|| bad("no kBasisLabels".into()))?);
    let kept: Vec<&str> = match mask {
        None => labels,
        Some(m) => {
            let m = list(m);
            if m.len() != labels.len() || m.iter().any(|b| *b != "0" && *b != "1") {
                return Err(bad(format!(
                    "kBasisMask {m:?} is not one 0 or 1 per kBasisLabel ({})",
                    labels.len()
                )));
            }
            labels
                .into_iter()
                .zip(m)
                .filter(|(_, b)| *b == "1")
                .map(|(l, _)| l)
                .collect()
        }
    };
    if kept.len() != td {
        return Err(bad(format!(
            "{} masked labels for {td} trajectory dimensions",
            kept.len()
        )));
    }
    let at = |l: &str| kept.iter().position(|k| *k == l);
    match (at("X"), at("Y")) {
        (Some(x), Some(y)) => Ok([x, y]),
        _ => Err(bad(format!("no X and Y among the masked labels {kept:?}"))),
    }
}

/// The trajectory columns holding kx and ky in a file of `td` trajectory dimensions: 0 and 1 for
/// [`SLICE_GEOMETRY`] or no `kBasisType` at td 2 or 3 (the owner's `traj[..., :2]`), the `X` and
/// `Y` labels for [`HARMONICS`] (column 0 is the B0 phase term). Anything else is refused by name.
/// The flag is whether the header declares a `kBasisType`, whose k is stored in rad/m.
pub fn k_columns(xml: &str, td: usize) -> Result<([usize; 2], bool)> {
    let leaves = leaves(xml)?;
    let strings = trajectory_strings(&leaves);
    let get = |n: &str| strings.iter().find(|(k, _)| *k == n).map(|(_, v)| *v);
    let basis = get("kBasisType");
    match basis {
        None | Some(SLICE_GEOMETRY) if td == 2 || td == 3 => Ok(([0, 1], basis.is_some())),
        Some(HARMONICS) => Ok((
            harmonic_columns(get("kBasisLabels"), get("kBasisMask"), td)?,
            true,
        )),
        basis => Err(Error::Value(format!(
            "ISMRMRD trajectory of {td} dimensions with kBasisType {basis:?} is not served: \
             which columns hold kx and ky is known for {SLICE_GEOMETRY:?} or none at td 2 or 3, \
             and for {HARMONICS:?}"
        ))),
    }
}

#[cfg(test)]
#[path = "tests_ismrmrd_matrix.rs"]
mod tests;
