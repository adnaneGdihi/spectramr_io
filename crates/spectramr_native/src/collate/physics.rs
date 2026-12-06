//! `PhysicsCollateStrategy`'s tensor rule: stack items of equal shape; otherwise pad ONE axis at
//! its end with zeros (`_pad_and_stack_with_mask`) -- axis 0 of 1-D items, the varying axis of
//! 2-D items (axis 0 first), the last axis of anything else -- with a `(B, max)` mask of the
//! valid entries. Items that still differ off that axis raise the stack's message on the
//! padded shapes, as the owner's `torch.stack` does.
//! Equivalence: bitwise with the owner (tests/unit/data/plane/collation). Peak memory: one pad map
//! per padded item.

use super::super::core::error::Result;
use super::super::kernels::math::stack::{Stacked, stackable};
use super::column::{Column, Place, pad_maps};

#[derive(Clone, Debug, PartialEq)]
pub struct PhysicsPlan {
    pub col: Column,
    /// `Some((valid, len))` when the items were padded: the mask's rows.
    pub mask: Option<(Vec<usize>, usize)>,
}

/// The axis `_pad_and_stack_with_mask` pads for items of rank `ndim`.
fn pad_axis(shapes: &[&[usize]], ndim: usize) -> usize {
    match ndim {
        1 => 0,
        2 if shapes.iter().any(|s| s[0] != shapes[0][0]) => 0,
        2 if shapes.iter().any(|s| s[1] != shapes[0][1]) => 1,
        _ => ndim - 1,
    }
}

pub fn plan(shapes: &[&[usize]]) -> Result<PhysicsPlan> {
    let first = shapes[0];
    if shapes.iter().all(|s| *s == first) {
        return Ok(PhysicsPlan {
            col: Column::stacked(shapes.len(), first),
            mask: None,
        });
    }
    if first.is_empty() || shapes.iter().any(|s| s.len() != first.len()) {
        stackable(Stacked::Tensors, &[], shapes)?;
    }
    let axis = pad_axis(shapes, first.len());
    let max = shapes.iter().map(|s| s[axis]).max().unwrap_or(0);
    let mut finals = Vec::with_capacity(shapes.len());
    let mut places = Vec::with_capacity(shapes.len());
    for s in shapes {
        let mut f = s.to_vec();
        f[axis] = max;
        if f == *s {
            places.push(Place::copy());
        } else {
            let mut widths = vec![(0, 0); s.len()];
            widths[axis] = (0, max - s[axis]);
            places.push(Place::gather(pad_maps(s, &widths)?));
        }
        finals.push(f);
    }
    stackable(Stacked::Tensors, &[], &finals)?;
    Ok(PhysicsPlan {
        col: Column {
            slot: finals[0].clone(),
            places,
            merge_leading: false,
        },
        mask: Some((shapes.iter().map(|s| s[axis]).collect(), max)),
    })
}
