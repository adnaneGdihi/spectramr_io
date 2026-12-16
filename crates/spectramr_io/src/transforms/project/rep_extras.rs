//! What `RepetitionTarget` serves besides the target for the group it serves under public names (the
//! `emit_*` blocks of M4Raw's `_load_item`), each repetition phase-aligned onto the input:
//!
//! - `input_alt` (`emit_alternate_input`): the repetition loaded after the input (the owner's
//!   `(k + 1) % n`), at its served position;
//! - `heldout_a`, `heldout_b` (`emit_heldout_repetitions`): the last served repetition and served
//!   position 1, `heldout_b` zeros with fewer than three;
//! - `target_alt` (`emit_target_alt`): served position 2, zeros with fewer than three;
//! - `kspace_reps` (the n2n stack, decision `stack`): the input, then every other repetition in
//!   served order; the input alone under a split target (`r2r`, `nullspace_r2r`). Complex
//!   `(P S, C, H, W)` when the coil head combines, else `(S, P C, H, W)`, whose float layout is the
//!   parts' layouts concatenated on the channel axis.
//!
//! The counts each rule needs (all loaded for `target_alt`, two for the held-out pair) and the
//! presence flags are the source's. Alignments come from the caller's cache, shared with the
//! target. Equivalence: bitwise M4Raw's extras before M8d-3. Peak memory: the kept alignments and
//! the stack.

use super::super::super::core::error::Result;
use super::super::super::kernels::math::Real;
use num_complex::Complex;
use std::rc::Rc;

/// The `emit_*` options.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Extras {
    pub alt: bool,
    pub heldout: bool,
    pub target_alt: bool,
}

impl Extras {
    pub fn any(self) -> bool {
        self.alt || self.heldout || self.target_alt
    }
}

type Aligned<T> = Rc<Vec<Complex<T>>>;

/// The extras of `n` served repetitions of `len` values each, in the owner's key order; `alt` the
/// served position of `input_alt`, `aligned(j)` served position `j` aligned onto the input.
pub fn extras<T: Real>(
    e: Extras,
    (n, len, alt): (usize, usize, usize),
    aligned: &mut dyn FnMut(usize) -> Result<Aligned<T>>,
) -> Result<Vec<(&'static str, Aligned<T>)>> {
    let zeros = || Rc::new(vec![Complex::new(T::ZERO, T::ZERO); len]);
    let mut out = Vec::new();
    if e.alt {
        out.push(("input_alt", aligned(alt)?));
    }
    if e.heldout {
        out.push(("heldout_a", aligned(n - 1)?));
        out.push(("heldout_b", if n >= 3 { aligned(1)? } else { zeros() }));
    }
    if e.target_alt {
        out.push(("target_alt", if n >= 3 { aligned(2)? } else { zeros() }));
    }
    Ok(out)
}

/// The n2n stack of `views` (served order, the input first) laid out for the coil head when
/// `combine`, else coil-interleaved per slice; `(values, shape)`.
pub fn stack<T: Real>(
    views: &[&[Complex<T>]],
    split: bool,
    combine: bool,
    [s, c, h, w]: [usize; 4],
    aligned: &mut dyn FnMut(usize) -> Result<Aligned<T>>,
) -> Result<(Vec<Complex<T>>, [usize; 4])> {
    let others = if split {
        Vec::new()
    } else {
        (1..views.len())
            .map(&mut *aligned)
            .collect::<Result<Vec<_>>>()?
    };
    let mut parts: Vec<&[Complex<T>]> = vec![views[0]];
    parts.extend(others.iter().map(|a| a.as_slice()));
    let p = parts.len();
    if combine {
        return Ok((parts.concat(), [p * s, c, h, w]));
    }
    let plane = c * h * w;
    let mut out = Vec::with_capacity(p * s * plane);
    for sl in 0..s {
        for z in &parts {
            out.extend_from_slice(&z[sl * plane..(sl + 1) * plane]);
        }
    }
    Ok((out, [s, p * c, h, w]))
}
