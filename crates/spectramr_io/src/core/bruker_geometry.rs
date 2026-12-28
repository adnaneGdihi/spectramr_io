//! The affine of a ParaVision `2dseq` in the LPS patient frame, from `visu_pars`.
//!
//! `VisuCoreOrientation` holds, per frame, a 3x3 matrix whose rows are the image axes in patient
//! coordinates, `VisuCorePosition` the centre of the frame's first voxel, `VisuCoreExtent` the
//! field of view. The affine maps the stored `(x, y, slice)` or `(x, y, z)` indices. The slice
//! column of a 2-D stack is the measured step between slice positions. It is `None` when no one
//! affine describes the frames: several slice packages, uneven steps, or missing parameters; the
//! per-frame positions and orientations are always reported.

use super::error::{Error, Result};
use super::geometry::{Affine, Frame, affine, affine_attr, spacing};
use super::jcampdx::Params;
use super::reader::{Attr, Attrs, f64_array};

/// Largest difference, in mm or as a cosine, between steps or axes taken as equal.
const TOL: f64 = 1e-3;

type V3 = [f64; 3];

fn rows<const N: usize>(visu: &Params, key: &str) -> Result<Option<Vec<[f64; N]>>> {
    let Some(v) = visu.floats(key)? else {
        return Ok(None);
    };
    let (rows, rest) = v.as_chunks::<N>();
    if rows.is_empty() || !rest.is_empty() {
        return Err(Error::Value(format!(
            "visu_pars: ##${key} has {} values, not a multiple of {N}",
            v.len()
        )));
    }
    Ok(Some(rows.to_vec()))
}

fn close(a: &[f64], b: &[f64]) -> bool {
    a.iter().zip(b).all(|(a, b)| (a - b).abs() <= TOL)
}

/// A frame group: its length and name (`FG_SLICE`, ...).
pub type Group = (usize, String);

/// The frame groups, fastest first.
pub fn frame_groups(visu: &Params) -> Result<Vec<Group>> {
    let records = visu.structs("VisuFGOrderDesc")?.unwrap_or_default();
    let group = |g: &Vec<String>| Some((g.first()?.parse().ok()?, g.get(1)?.clone()));
    records
        .iter()
        .map(|g| group(g).ok_or_else(|| Error::Value(format!("VisuFGOrderDesc record {g:?}"))))
        .collect()
}

/// Frames from one slice to the next, and the slices: the `FG_SLICE` group, else all frames.
fn slices(groups: &[Group], frames: usize) -> (usize, usize) {
    let mut stride = 1usize;
    for (n, name) in groups {
        if name == "FG_SLICE" {
            return (stride, *n);
        }
        stride = stride.saturating_mul(*n);
    }
    (1, if groups.is_empty() { frames } else { 1 })
}

fn stack_affine(
    visu: &Params,
    size: &[usize],
    (groups, frames): (&[Group], usize),
    positions: &[V3],
    axes: &[[f64; 9]],
) -> Result<Option<Affine>> {
    let extent = visu.floats("VisuCoreExtent")?.unwrap_or_default();
    let spatial = visu
        .values("VisuCoreDimDesc")?
        .is_none_or(|d| d.iter().all(|w| *w == "spatial"));
    if size.len() < 2 || extent.len() < size.len() || !spatial {
        return Ok(None);
    }
    if !axes.iter().all(|a| close(a, &axes[0])) {
        return Ok(None);
    }
    let axis = |k: usize, mm: f64| -> V3 { std::array::from_fn(|i| axes[0][3 * k + i] * mm) };
    let step = |k: usize| axis(k, extent[k] / size[k] as f64);
    let mut origin = positions[0];
    let third = if size.len() == 3 {
        if !positions.iter().all(|p| close(p, &origin)) {
            return Ok(None);
        }
        let s = step(2);
        let reversed = visu
            .string("VisuCoreDiskSliceOrder")?
            .is_some_and(|o| o.eq_ignore_ascii_case("disk_reverse_slice_order"));
        if reversed {
            // The position is that of the last stored plane.
            let last = (size[2] - 1) as f64;
            origin = std::array::from_fn(|i| origin[i] + last * s[i]);
            s.map(|v| -v)
        } else {
            s
        }
    } else {
        let (stride, count) = slices(groups, frames);
        // Positions are given per frame, per slice, or once.
        let stride = if positions.len() == count { 1 } else { stride };
        let at = |s: usize| positions.get(s * stride);
        let gap = |s: usize| -> Option<V3> {
            let (a, b) = (at(s)?, at(s + 1)?);
            Some(std::array::from_fn(|i| b[i] - a[i]))
        };
        if count > 1 {
            let Some(first) = gap(0).filter(|g| !close(g, &[0.0; 3])) else {
                return Ok(None);
            };
            if !(1..count - 1).all(|s| gap(s).is_some_and(|g| close(&g, &first))) {
                return Ok(None);
            }
            first
        } else {
            match visu.float("VisuCoreFrameThickness")? {
                Some(t) => axis(2, t),
                None => return Ok(None),
            }
        }
    };
    Ok(Some(affine([step(0), step(1), third], origin)))
}

pub fn attrs(visu: &Params, size: &[usize], groups: &[Group], frames: usize) -> Result<Attrs> {
    let positions = rows::<3>(visu, "VisuCorePosition")?;
    let axes = rows::<9>(visu, "VisuCoreOrientation")?;
    let m = match (&positions, &axes) {
        (Some(p), Some(a)) => stack_affine(visu, size, (groups, frames), p, a)?,
        _ => None,
    };
    let spacing = m.map_or(Attr::None, |m| {
        Attr::Tuple(spacing(&m).map(Attr::Float).to_vec())
    });
    Ok(vec![
        ("affine".into(), m.as_ref().map_or(Attr::None, affine_attr)),
        ("frame".into(), Frame::Lps.name().into()),
        ("spacing".into(), spacing),
        (
            "frame_positions".into(),
            positions.map_or(Attr::None, |p| {
                f64_array(&[p.len(), 3], p.into_iter().flatten())
            }),
        ),
        (
            "frame_orientations".into(),
            axes.map_or(Attr::None, |a| {
                f64_array(&[a.len(), 3, 3], a.into_iter().flatten())
            }),
        ),
        (
            "slice_thickness_mm".into(),
            Attr::from(visu.float("VisuCoreFrameThickness")?),
        ),
    ])
}
