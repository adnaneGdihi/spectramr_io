//! `CropOrPad` (`data/volumes/crop_or_pad.py`) over the spatial axes of a `(C, W, H, D)` volume.
//!
//! The owner computes a pad and a crop per axis, then pads FIRST and crops the padded result;
//! here the two compose into one map per axis, so the volume is written once. Centred placement
//! puts the odd voxel at the START for both: `ceil(d/2)` before, `floor(d/2)` after
//! (`_get_six_bounds_parameters`). `location="random"` draws the crop start from torch's global
//! generator; here the start is injected ([`Plan::with_crop_start`]) and only the placement is
//! bitwise. `only_crop` / `only_pad` drop the other half as the owner does. The mask-centred mode
//! (`mask_name`) is not implemented.

use super::super::super::core::error::{Error, Result};
use super::gather::FILL;
use super::pad::{PadMode, pad_map};

/// `(before, after)` voxels per spatial axis, each `None` when nothing is padded or cropped (the
/// owner's `padding_params` / `cropping_params`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Plan {
    pub padding: Option<[(usize, usize); 3]>,
    pub cropping: Option<[(usize, usize); 3]>,
}

fn halves(d: [usize; 3]) -> Option<[(usize, usize); 3]> {
    if d == [0; 3] {
        return None;
    }
    Some(d.map(|v| (v.div_ceil(2), v / 2)))
}

impl Plan {
    /// Centred plan of `src` to `target`, as `_compute_center_crop_or_pad` then the `only_*` flags.
    pub fn centred(
        src: [usize; 3],
        target: [usize; 3],
        only_crop: bool,
        only_pad: bool,
    ) -> Result<Plan> {
        if only_crop && only_pad {
            return Err(Error::Value(
                "only_crop and only_pad cannot both be True".into(),
            ));
        }
        if target.contains(&0) {
            return Err(Error::Value(format!(
                "target shape {target:?} must be positive"
            )));
        }
        let crop = [0, 1, 2].map(|a| src[a].saturating_sub(target[a]));
        let pad = [0, 1, 2].map(|a| target[a].saturating_sub(src[a]));
        Ok(Plan {
            padding: if only_crop { None } else { halves(pad) },
            cropping: if only_pad { None } else { halves(crop) },
        })
    }

    /// The random-location variant with the drawn crop starts injected: `start[a]` of the
    /// `src - target` voxels go before. A start beyond the excess raises.
    pub fn with_crop_start(mut self, start: [usize; 3]) -> Result<Plan> {
        if let Some(c) = self.cropping.as_mut() {
            for (a, (b, e)) in c.iter_mut().enumerate() {
                let total = *b + *e;
                if start[a] > total {
                    return Err(Error::Value(format!(
                        "axis {a}: crop start {} beyond the {total} cropped voxels",
                        start[a]
                    )));
                }
                *b = start[a];
                *e = total - start[a];
            }
        }
        Ok(self)
    }

    /// Spatial shape after the plan is applied to `src`.
    pub fn out_shape(&self, src: [usize; 3]) -> Result<[usize; 3]> {
        let mut out = src;
        for a in 0..3 {
            let (pb, pe) = self.padding.map_or((0, 0), |p| p[a]);
            let (cb, ce) = self.cropping.map_or((0, 0), |c| c[a]);
            out[a] = src[a]
                .checked_add(pb)
                .and_then(|v| v.checked_add(pe))
                .and_then(|v| v.checked_sub(cb))
                .and_then(|v| v.checked_sub(ce))
                .ok_or_else(|| Error::Value(format!("axis {a}: plan does not fit {src:?}")))?;
        }
        Ok(out)
    }

    /// Maps over the four axes of a `(C, W, H, D)` volume: the pad map, then the crop window.
    pub fn maps(&self, shape: &[usize], mode: PadMode) -> Result<Vec<Vec<isize>>> {
        if shape.len() != 4 {
            return Err(Error::Value(format!(
                "CropOrPad takes a (C, W, H, D) volume, got shape {shape:?}"
            )));
        }
        let src = [shape[1], shape[2], shape[3]];
        let out = self.out_shape(src)?;
        let mut maps = vec![(0..shape[0] as isize).collect::<Vec<_>>()];
        for a in 0..3 {
            let (pb, pe) = self.padding.map_or((0, 0), |p| p[a]);
            let (cb, _) = self.cropping.map_or((0, 0), |c| c[a]);
            let padded = pad_map(src[a], pb, pe, mode, a)?;
            maps.push(padded[cb..cb + out[a]].to_vec());
        }
        Ok(maps)
    }
}

/// Voxels for a target in `mm` / `cm` (`_resolve_target_voxels`): Python's `round`, i.e. half to
/// even, of `value * factor / spacing`; `None` keeps the source size. A result below 1 raises.
pub fn target_voxels(
    target: [Option<f64>; 3],
    units: &str,
    spacing: [f64; 3],
    src: [usize; 3],
) -> Result<[usize; 3]> {
    let factor = match units {
        "voxels" => None,
        "mm" => Some(1.0),
        "cm" => Some(10.0),
        _ => {
            return Err(Error::Value(format!(
                "units must be 'voxels', 'mm', or 'cm', got {units:?}"
            )));
        }
    };
    let mut out = [0usize; 3];
    for a in 0..3 {
        let v = match (target[a], factor) {
            (None, _) => src[a] as f64,
            (Some(t), None) if t.fract() != 0.0 || t <= 0.0 => {
                return Err(Error::Value(format!(
                    "target_shape must hold positive integers in voxels, got {t}"
                )));
            }
            (Some(t), None) => t,
            (Some(t), Some(f)) => (t * f / spacing[a]).round_ties_even(),
        };
        if !(v >= 1.0 && v < 2f64.powi(52)) {
            return Err(Error::Value(format!(
                "Resolved target shape must be positive in all axes, got {v} on axis {a}"
            )));
        }
        out[a] = v as usize;
    }
    Ok(out)
}

/// True when every map entry of `maps` is a source index (no fill written).
pub fn writes_no_fill(maps: &[Vec<isize>]) -> bool {
    maps.iter().all(|m| !m.contains(&FILL))
}
