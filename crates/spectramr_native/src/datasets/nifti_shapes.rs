//! The image of `OracleBssfpDataset` (`oracle_bssfp`, `oracle_bssfp_dataset.py`), in the owner's
//! `NiftiImages` shape: each file read as `NiftiStrategy` does, then squeezed (`.squeeze()`). The
//! stack must then be `(H, W, 2N)` and is served `(2N, H, W, 1)`; the B0 map `(H, W)` becomes
//! `(1, H, W, 1)`. Equivalence: bitwise (a permutation and reshapes).

use super::super::core::error::{Error, Result};
use super::super::sample::Array;
use super::super::sample::layout::permute_bytes;
use super::super::sample::pyrepr;

/// The per-owner image shape of a `NiftiImages` family.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Shape {
    /// `NiftiStrategy.load`'s `(C, X, Y, Z)`.
    Volume,
    /// `OracleBssfpDataset`'s squeezed stack and B0 map.
    Bssfp,
}

impl Shape {
    pub fn of(family: &str) -> Shape {
        match family {
            "oracle_bssfp" => Shape::Bssfp,
            _ => Shape::Volume,
        }
    }
}

/// `t.squeeze()`: every axis of size one dropped.
fn squeezed(x: Array<'static>) -> Result<Array<'static>> {
    let shape: Vec<usize> = x.shape().iter().copied().filter(|&n| n != 1).collect();
    x.reshaped(&shape)
}

/// `_load_stack`: the squeezed `(H, W, 2N)` stack as `(2N, H, W, 1)`.
pub fn bssfp_stack(x: Array<'static>) -> Result<Array<'static>> {
    let x = squeezed(x)?;
    let sh = x.shape().to_vec();
    if sh.len() != 3 || sh[2] % 2 != 0 {
        return Err(Error::Value(format!(
            "oracle_bssfp stack must be a real-interleaved [H, W, 2N] NIfTI (even channel axis \
             = N real + N imag), got shape {}.",
            pyrepr::shape(&sh)
        )));
    }
    let mut out = Array::zeros_of(x.dtype(), &[sh[2], sh[0], sh[1]])?;
    permute_bytes(
        x.bytes(),
        x.dtype().size(),
        x.shape(),
        &[2, 0, 1],
        out.bytes_mut()?,
        1,
    )?;
    out.reshaped(&[sh[2], sh[0], sh[1], 1])
}

/// `_load_map`, then `unsqueeze(-1)`: a squeezed 2-D map gains a leading axis, then a trailing one.
pub fn bssfp_map(x: Array<'static>) -> Result<Array<'static>> {
    let x = squeezed(x)?;
    let mut sh = x.shape().to_vec();
    if sh.len() == 2 {
        sh.insert(0, 1);
    }
    sh.push(1);
    x.reshaped(&sh)
}
