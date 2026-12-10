//! The aliased voxel sets of SENSE along the phase-encode axis (`degradations/catalogue/
//! sense_core.py::alias_plan` on a one-slice plane, `R_z = 1`): rows `0..H` are padded to a
//! multiple of `R`, and set `y0 < H_p / R` holds rows `y0 + j H_p / R`, `j < R`. The sets
//! partition the padded plane, so [`scatter`] of one value per member is a bijection onto it.
//! [`gather`] reads a set's members from a row-major `(H, W)` plane, a row past `H` as the map
//! edge ([`Pad::Replicate`], the coil maps) or as zero ([`Pad::Zero`], the image).

use super::super::core::error::{Error, Result};

#[derive(Clone, Copy, Debug)]
pub struct AliasPlan {
    h: usize,
    r: usize,
    sets: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Pad {
    Replicate,
    Zero,
}

impl AliasPlan {
    pub fn new(h: usize, r: usize) -> Result<Self> {
        if h == 0 || r == 0 {
            return Err(Error::Value(format!(
                "alias sets need H >= 1 and R >= 1, got H = {h}, R = {r}"
            )));
        }
        Ok(Self {
            h,
            r,
            sets: h.div_ceil(r),
        })
    }

    /// Number of sets, `H_p / R`.
    pub fn sets(&self) -> usize {
        self.sets
    }

    /// Members per set, `R`.
    pub fn size(&self) -> usize {
        self.r
    }

    pub fn rows(&self) -> usize {
        self.h
    }

    /// The padded row of member `j` of set `y0`.
    pub fn member(&self, y0: usize, j: usize) -> usize {
        y0 + j * self.sets
    }
}

/// Column `x` of the members of set `y0` of `plane` into `out` (`R` values).
pub fn gather<T: Copy + Default>(
    plane: &[T],
    w: usize,
    plan: &AliasPlan,
    (y0, x): (usize, usize),
    pad: Pad,
    out: &mut [T],
) {
    for (j, o) in out.iter_mut().enumerate().take(plan.r) {
        let y = plan.member(y0, j);
        *o = match (y < plan.h, pad) {
            (true, _) => plane[y * w + x],
            (false, Pad::Replicate) => plane[(plan.h - 1) * w + x],
            (false, Pad::Zero) => T::default(),
        };
    }
}

/// `vals[j]` to member `j` of set `y0` at column `x`; a member past `H` is dropped (the crop).
pub fn scatter<T: Copy>(
    plane: &mut [T],
    w: usize,
    plan: &AliasPlan,
    (y0, x): (usize, usize),
    vals: &[T],
) {
    for (j, v) in vals.iter().enumerate().take(plan.r) {
        let y = plan.member(y0, j);
        if y < plan.h {
            plane[y * w + x] = *v;
        }
    }
}
