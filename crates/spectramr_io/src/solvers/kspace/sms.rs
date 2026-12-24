//! The backend operations of slice-GRAPPA ([`super::slice_grappa`]) beyond those of `calib`: the
//! CAIPI phase, the calibration channels, the normal equations assembled from one Gram matrix and
//! the zero padding of the planes.
//!
//! A slice shifted by `d` of the field of view (towards increasing index, circularly) has its
//! sample at frequency `m` from the k-space centre `n / 2` multiplied by `exp(-2 pi i d m)`. That
//! depends on `m` alone, so a centred calibration crop takes the same phase as the full plane.

use super::calib;
use crate::core::error::{Error, Result};
use crate::solvers::params::Params;
use crate::solvers::space::{C32, Lead};
use std::ops::Range;

/// The collapse of one call: `slices` slices of `coils` coils, shifted along `w` or `h`.
#[derive(Clone, Copy, Debug)]
pub struct Sms {
    pub slices: usize,
    pub coils: usize,
    pub along_w: bool,
}

/// The shifts of `method`, one for each of `slices`, on the host. One of a whole field of view or more
/// is refused: it was given in samples, and would act as its fraction alone.
pub fn shifts<'a>(method: &str, p: &'a Params, slices: usize) -> Result<&'a [f32]> {
    let values = p.host("shifts")?;
    let bad = values.iter().find(|d| d.is_nan() || d.abs() >= 1.0);
    match bad {
        Some(d) => Err(Error::Value(format!(
            "{method}: shifts are fractions of the field of view, between -1 and 1; got {d}"
        ))),
        None if values.len() != slices => Err(Error::Value(format!(
            "{method}: {} shifts for {slices} slices",
            values.len()
        ))),
        None => Ok(values),
    }
}

/// The entry of [`Ops::assemble`]'s table that contributes nothing.
pub const NONE: u32 = u32::MAX;

/// What [`Ops::turned`] can do in one pass over the maps.
pub enum Turned<W> {
    None,
    /// Some items' planes.
    Some(W),
    All(W),
}

impl<W> Turned<W> {
    /// `w`, which does `done` of the planes of `lead`.
    pub fn of(w: W, done: usize, lead: Lead) -> Self {
        match done {
            0 => Turned::None,
            n if n == lead.items * lead.frames => Turned::All(w),
            _ => Turned::Some(w),
        }
    }
}

/// `exp(-2 pi i d m)` of every index along an axis of `n`, `m` counted from `n / 2`.
pub fn ramp(d: f32, n: usize) -> Vec<C32> {
    (0..n)
        .map(|k| {
            let turns = f64::from(d) * (k as f64 - (n / 2) as f64);
            let (s, c) = (-std::f64::consts::TAU * turns).sin_cos();
            C32::new(c as f32, s as f32)
        })
        .collect()
}

/// The ramp of every slice in the DFT's order, `(slices, n)`.
pub fn turns(shifts: &[f32], m: Sms, (h, w): (usize, usize)) -> Vec<C32> {
    let n = if m.along_w { w } else { h };
    let own = |&d: &f32| {
        let mut r = ramp(d, n);
        r.rotate_left(n / 2);
        r
    };
    shifts.iter().flat_map(own).collect()
}

pub trait Ops: calib::Ops {
    /// `out (items, slices + 1, coils, h, w)`: plane 0 the sum of the phased slices of
    /// `x (lead, slices, coils, h, w)`, plane `1 + s` slice `s` phased alone. `lead` is 1 or items.
    #[allow(clippy::too_many_arguments)]
    fn slice_channels(
        &self,
        shifts: &Self::Weights,
        m: Sms,
        plane: (usize, usize),
        lead: usize,
        x: &Self::Vector,
        out: &mut Self::Vector,
    ) -> Result<()>;
    /// Takes the CAIPI phase out of `x (items, slices, coils, h, w)`.
    fn unshift(
        &self,
        shifts: &Self::Weights,
        m: Sms,
        plane: (usize, usize),
        x: &mut Self::Vector,
    ) -> Result<()>;
    /// `mask^2` and the CAIPI phases as the weights of [`Space::gram`](crate::solvers::space::Space::gram)
    /// with the slices as its map sets, for the planes whose mask changes along the phase's axis
    /// alone: the transforms along the other cancel. `gram` leaves other planes as they are.
    fn turned(
        &self,
        shifts: &[f32],
        m: Sms,
        plane: (usize, usize),
        mask: (&Self::Weights, Lead),
    ) -> Result<Turned<Self::Weights>>;
    /// A vector of the length of `x`, whose items need not be the call's.
    fn like(&self, x: &Self::Vector) -> Result<Self::Vector>;
    /// `out` = the `(slices, coils, h, w)` blocks of `x` with every plane of slice `s` moved round by
    /// `by[s]` samples, less than the axis has, towards increasing index.
    fn roll_slices(
        &self,
        by: &Self::Indices,
        m: Sms,
        plane: (usize, usize),
        x: &Self::Vector,
        out: &mut Self::Vector,
    ) -> Result<()>;
    /// `out[i][j] = sum_p gram[map_p(i)][map_p(j)]`, `out` of `n x n` and `gram` of `from x from`
    /// per item, `map (parts, n)`; an entry [`NONE`] adds nothing.
    fn assemble(
        &self,
        map: &Self::Indices,
        parts_n_from: (usize, usize, usize),
        items: Range<usize>,
        gram: &Self::Wide,
        out: &mut Self::Wide,
    ) -> Result<()>;
    /// Copies item 0 of `x` to every item.
    fn share(&self, x: &mut Self::Vector) -> Result<()>;
    /// `planes` planes per item: `x (inner)` into the zeroed `out (outer)` at `at`.
    fn pad(
        &self,
        planes: usize,
        inner: (usize, usize),
        outer: (usize, usize),
        at: (usize, usize),
        x: &Self::Vector,
        out: &mut Self::Vector,
    ) -> Result<()>;
}
