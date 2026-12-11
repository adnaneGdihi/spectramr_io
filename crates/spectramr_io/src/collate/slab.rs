//! `SlabCollateStrategy`: the image plan of every key, then a 5-D `input` with depth folded into
//! channels (`(B, C, H, W, D) -> (B, C*D, H, W)`, channel-major) and a 5-D `target` reduced to
//! its centre depth slice, folded the same way, or kept. Both are placements of the items (a
//! permutation, or the last axis's map cut to one index), so no stacked slab is materialised;
//! the owner's centre slice is a strided view of the whole slab, this one a contiguous tensor
//! of the same values.
//! Equivalence: bitwise with the owner (tests/unit/data/plane/collation). The `middle` target is
//! contiguous where the owner returns a strided view. Peak memory: plans only.

use super::super::core::error::{Error, Result};
use super::super::kernels::math::gather::identity_maps;
use super::super::sample::pyrepr;
use super::image::KeyPlan;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Target {
    Middle,
    Flatten,
    Keep,
}

impl Target {
    pub fn parse(s: &str) -> Result<Target> {
        Ok(match s {
            "middle" => Target::Middle,
            "flatten" => Target::Flatten,
            "keep" => Target::Keep,
            other => {
                return Err(Error::Value(format!(
                    "Unknown slab target_mode {}. Valid: 'middle' (centre depth slice), \
                     'flatten' (depth folded into channels), 'keep' (5-D target untouched). An \
                     unrecognised value used to fall through to 'keep' silently.",
                    pyrepr::string(other)
                )));
            }
        })
    }
}

fn five_d(plan: &KeyPlan) -> bool {
    matches!(plan, KeyPlan::Tensor { col, .. } if col.slot.len() == 4 && !col.merge_leading)
}

/// `(C, H, W, D)` items written as `(C*D, H, W)` rows: channel-major depth fold.
fn fold(plan: &mut KeyPlan) {
    if let KeyPlan::Tensor { col, .. } = plan {
        let s = col.slot.clone();
        col.slot = vec![s[0] * s[3], s[1], s[2]];
        for p in &mut col.places {
            p.perm = Some(vec![0, 3, 1, 2]);
        }
    }
}

/// Each `(C, H, W, D)` item's slice `D // 2`, composed with its pad maps.
fn middle(plan: &mut KeyPlan, shapes: &[Vec<usize>]) {
    if let KeyPlan::Tensor { col, .. } = plan {
        let mid = col.slot[3] / 2;
        for (p, s) in col.places.iter_mut().zip(shapes) {
            let mut maps = p.maps.take().unwrap_or_else(|| identity_maps(s));
            maps[3] = vec![maps[3][mid]];
            p.maps = Some(maps);
        }
        col.slot.pop();
    }
}

/// Apply the slab step to the image plans of `keys` (`shapes[k]` are key k's item shapes).
pub fn apply(
    keys: &[String],
    plans: &mut [KeyPlan],
    shapes: &[Vec<Vec<usize>>],
    flat_input: bool,
    target: Target,
) {
    for ((key, plan), s) in keys.iter().zip(plans.iter_mut()).zip(shapes) {
        if !five_d(plan) {
            continue;
        }
        match (key.as_str(), target) {
            ("input", _) if flat_input => fold(plan),
            ("target", Target::Middle) => middle(plan, s),
            ("target", Target::Flatten) => fold(plan),
            _ => {}
        }
    }
}
