//! `RepetitionRegister` mode `onto_input_kspace`: every repetition of each served group translated
//! onto the group's input, in k-space, as M4Raw's `_register_to_anchor` (`m4raw_stores::apply`
//! before M8d-3): repetition `i` moves by `(ay - dy_i, ax - dx_i)` through
//! `kernels::shift::shift_kspace` (a float64 ramp), the anchor `a` being load position `p_order[0]`
//! and the shifts one per repetition in load order.
//!
//! The shifts come from the store (`p_shifts`, `(N, 2)` floats) or are estimated (`rep_estimate`,
//! needing `p_files`). With registration off, a group passes and a served shift or token raises; a
//! group of one repetition is not registered and is served none. An item with none of the groups
//! raises.
//!
//! Equivalence: bitwise the family's registration before M8d-3 (the same ramp on the same held
//! operands, the same estimate). Peak memory: the stack, moved in place, plus one window copy.

use super::super::super::core::dtype::DType;
use super::super::super::core::error::{Error, Result};
use super::super::super::kernels::math::Real;
use super::super::super::kernels::shift::shift_kspace;
use super::super::super::sample::array::PlaneElem;
use super::super::super::sample::repetition::{FILES, SHIFTS, WINDOW, key};
use super::super::super::sample::subject::{Entry, Meta, Subject};
use super::rep_estimate::{ShiftMemo, estimate, take_tokens, take_window};
use super::rep_group::{context, order, served, stack_shape};
use num_complex::Complex;
use std::sync::Arc;

/// Where a group's shifts come from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Source {
    Store,
    Estimate,
}

pub struct Group {
    pub prefixes: Vec<String>,
    pub source: Source,
    /// `registration: translation`; off, nothing moves.
    pub registration: bool,
    /// Shared read-only with the source (`KnownShifts`), so a slice entry reads its window once.
    pub memo: Arc<ShiftMemo>,
}

const STAGE: &str = "RepetitionRegister";

/// `p_shifts` removed: `(N, 2)` floats, one `(dy, dx)` per repetition in load order.
fn stored(s: &mut Subject<'_>, p: &str, n: usize, ctx: &str) -> Result<Vec<(f64, f64)>> {
    let got = s.remove(&key(p, SHIFTS)).ok();
    stored_of(p, n, ctx, got.as_ref())
}

/// The shifts a served `p_shifts` entry states, as [`stored`] (`None`: not served). One owner for
/// the host and the device description.
pub fn stored_of(p: &str, n: usize, ctx: &str, got: Option<&Entry<'_>>) -> Result<Vec<(f64, f64)>> {
    let k = key(p, SHIFTS);
    let values = match got {
        Some(Entry::Meta(Meta::Floats { shape, values, .. }))
            if shape.len() == 2 && shape[1] == 2 =>
        {
            values
        }
        Some(_) => return Err(Error::Value(format!("{k:?} is (n, 2) floats"))),
        None => {
            return Err(Error::Value(format!(
                "{STAGE} source 'store' needs {k:?}: the group {p:?} was served without its shifts"
            )));
        }
    };
    let all: Vec<(f64, f64)> = values
        .as_chunks::<2>()
        .0
        .iter()
        .map(|&[y, x]| (y, x))
        .collect();
    if all.len() != n {
        return Err(Error::Value(format!(
            "[M4Raw] {ctx}: {n} repetitions but {} registration shifts",
            all.len()
        )));
    }
    Ok(all)
}

fn moved<T: Real>(
    z: &mut [Complex<T>],
    n: usize,
    [s, c, h, w]: [usize; 4],
    all: &[(f64, f64)],
    anchor: usize,
) -> Result<()>
where
    Complex<T>: PlaneElem,
{
    let len = s * c * h * w;
    let (ay, ax) = all[anchor];
    for i in (0..n).filter(|&i| i != anchor) {
        let (dy, dx) = all[i];
        shift_kspace(&mut z[i * len..(i + 1) * len], (h, w), ay - dy, ax - dx)?;
    }
    Ok(())
}

impl Group {
    fn one(&self, s: &mut Subject<'_>, p: &str) -> Result<()> {
        let (k_shifts, k_files) = (key(p, SHIFTS), key(p, FILES));
        if !self.registration {
            return match [&k_shifts, &k_files, &key(p, WINDOW)]
                .into_iter()
                .find(|k| s.contains(k))
            {
                Some(k) => Err(Error::Value(format!(
                    "{STAGE}: {k:?} was served with registration off"
                ))),
                None => Ok(()),
            };
        }
        let o = order(s, STAGE, p)?;
        let n = o.len();
        let ctx = context(s, p)?;
        let (dt, s4) = stack_shape(s, STAGE, p, n)?;
        if n < 2 {
            return Ok(());
        }
        let all = match self.source {
            Source::Store => stored(s, p, n, &ctx)?.into(),
            Source::Estimate => {
                let tokens = take_tokens(s, p, n)?;
                let (sliced, win) = take_window(s, p, dt)?;
                let stack = s.image(p)?.data();
                self.memo.get_or(sliced, tokens, || match (sliced, &win) {
                    (true, None) => Err(Error::Runtime(format!(
                        "{STAGE}: {:?} said the shifts were known, and the stage holds none",
                        key(p, WINDOW)
                    ))),
                    _ => estimate(stack, win.as_ref(), n, s4),
                })?
            }
        };
        if all.len() != n {
            return Err(Error::Value(format!(
                "[M4Raw] {ctx}: {n} repetitions but {} registration shifts",
                all.len()
            )));
        }
        let im = s.image_mut(p)?;
        // A lifted Python image is borrowed; the move writes in place, so it owns a copy first.
        let mut a = im.take_data()?.into_owned();
        match dt {
            DType::C64 => moved(a.view_mut::<Complex<f32>>()?, n, s4, &all, o[0])?,
            _ => moved(a.view_mut::<Complex<f64>>()?, n, s4, &all, o[0])?,
        }
        im.replace_data(a)
    }

    pub fn apply(&self, s: &mut Subject<'_>) -> Result<()> {
        for p in served(s, STAGE, &self.prefixes)? {
            self.one(s, p)?;
        }
        Ok(())
    }
}
