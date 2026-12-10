//! What M4Raw's precomputed stores contribute to an item, the stores read once by their Python
//! owners at construction (`NexShiftStore`, `NoiseCovarianceStore`, both JSON) and handed in:
//!
//! - `nex_registration: translation` (`_register_to_anchor`, `_in_input_frame`): the group's shifts
//!   are the entry's derived `nex_shifts` `(n, 2)` float64 (`nex_shifts_<role>` per side of a
//!   cross-contrast pair), one per repetition in link order. Every
//!   repetition other than the input is translated onto it by `kernels::shift::shift_kspace`
//!   (`(ay - dy, ax - dx)` in float64), once, before the target and the extras: the owner registers
//!   the same repetition with the same shift each time it reads one, so this is its result
//!   (within the shift's 2 ulp, `kernels::shift`). The store is keyed on the repetitions that loaded; it holds the whole group's, so a
//!   group with some but not all repetitions loaded raises (the owner looks the subset up).
//! - The published `noise_covariance` (`_scan_covariance` from the store): the entry stamp
//!   `(C, C, 2)` float32 re/im, served as the owner's `(C, C)` complex64 tensor, bitwise.

use super::super::core::error::{Error, Result};
use super::super::kernels::math::Real;
use super::super::kernels::shift::shift_kspace;
use super::super::sample::{Array, Entry as Slot, Meta};
use super::index::Entry;
use super::m4raw_target::Reps;
use num_complex::Complex;

pub const SHIFTS: &str = "nex_shifts";
pub const COVARIANCE: &str = "noise_covariance";

/// The derived name of the shifts of the repetitions linked as `role`.
pub fn shifts_name(role: &str) -> String {
    match role {
        "rep" => SHIFTS.to_owned(),
        side => format!("{SHIFTS}_{side}"),
    }
}

/// The entry's per-repetition `(dy, dx)` shifts stored as `name`.
fn shifts(e: &Entry, name: &str) -> Result<Vec<(f64, f64)>> {
    let Some((shape, values)) = e.derived_floats(name) else {
        return Err(Error::Value(format!("{}: no stored {name}", e.path)));
    };
    if shape.len() != 2 || shape[1] != 2 {
        return Err(Error::Value(format!("{SHIFTS} is (n, 2), got {shape:?}")));
    }
    Ok(values
        .as_chunks::<2>()
        .0
        .iter()
        .map(|&[y, x]| (y, x))
        .collect())
}

/// Translates every repetition but the anchor onto it, `all[i]` being repetition `i`'s shift in
/// the order of `reps` (the anchor first, after `put_first`). Shared by the store and the estimate.
pub fn apply<T: Real>(reps: &mut Reps<T>, all: &[(f64, f64)], anchor: usize) -> Result<()>
where
    Complex<T>: super::super::sample::array::PlaneElem,
{
    if all.len() != reps.reps.len() || anchor >= all.len() {
        return Err(Error::Value(format!(
            "[M4Raw] {}: {} repetitions but {} registration shifts",
            reps.context,
            reps.reps.len(),
            all.len()
        )));
    }
    let s = reps.shape4();
    let (ay, ax) = all[anchor];
    let others = (0..all.len()).filter(|&i| i != anchor);
    for (rep, i) in reps.reps.iter_mut().skip(1).zip(others) {
        let (dy, dx) = all[i];
        shift_kspace(rep, (s[2], s[3]), ay - dy, ax - dx)?;
    }
    Ok(())
}

/// The store's shifts of the group linked as `role` when it registers (`on`, at least two of
/// `n_paths` loaded), in load order: `None` when it does not. A partly loaded group raises.
pub fn served_shifts(
    e: &Entry,
    role: &str,
    on: bool,
    (loaded, n_paths): (usize, usize),
    context: &str,
) -> Result<Option<Vec<(f64, f64)>>> {
    if !on || loaded < 2 {
        return Ok(None);
    }
    let all = shifts(e, &shifts_name(role))?;
    if loaded != n_paths || all.len() != n_paths {
        return Err(Error::Key(format!(
            "[M4Raw] {context}: {loaded} of {n_paths} repetitions loaded, and the shift store \
             holds the whole group's shifts only (the owner registers on the loaded subset's entry)"
        )));
    }
    Ok(Some(all))
}

/// Translates every repetition but the input (drawn link `link`, now at position 0) onto it by the
/// shifts of `role`; whether it did (the owner stamps `nex_shift_source` then).
pub fn register<T: Real>(
    e: &Entry,
    role: &str,
    on: bool,
    reps: &mut Reps<T>,
    link: usize,
) -> Result<bool>
where
    Complex<T>: super::super::sample::array::PlaneElem,
{
    let counts = (reps.loaded.len(), reps.n_paths);
    let Some(all) = served_shifts(e, role, on, counts, &reps.context)? else {
        return Ok(false);
    };
    apply(reps, &all, link)?;
    Ok(true)
}

/// The `noise_covariance` stamp as a `(C, C)` complex64 array.
pub fn covariance(slots: &mut [(String, Slot<'static>)]) -> Result<()> {
    for (_, v) in slots.iter_mut().filter(|(k, _)| k == COVARIANCE) {
        let Slot::Meta(Meta::Floats { shape, values, .. }) = v else {
            return Err(Error::Value(format!(
                "{COVARIANCE} is a (C, C, 2) float32 array"
            )));
        };
        let [a, b, 2] = shape[..] else {
            return Err(Error::Value(format!(
                "{COVARIANCE} is (C, C, 2), got {shape:?}"
            )));
        };
        let z: Vec<Complex<f32>> = values
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&[re, im]| Complex::new(re as f32, im as f32))
            .collect();
        *v = Slot::Array {
            data: Array::owned(&[a, b], z)?,
            bool: false,
        };
    }
    Ok(())
}
