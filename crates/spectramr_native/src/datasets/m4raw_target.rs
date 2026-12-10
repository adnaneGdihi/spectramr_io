//! The NEX target and the extra repetitions of an M4Raw item, input fixed at repetition 0
//! (`_nex_target`, `_average_reps`, `_in_input_frame` and the `emit_*` blocks of `_load_item`).
//!
//! - `complex_mean`: the mean of the kept repetitions (`repetition::mean`); `phase_aligned_mean`:
//!   the mean of each aligned onto the input (`repetition::phase_align`); `rep_pair`: rep 1 aligned
//!   onto the input; `same_repetition`, `use_repetitions=False` or one repetition: repetition 0.
//! - `r2r`, `nullspace_r2r` (split by the Noise2Noise strategy): read only under the stack, which
//!   holds the input alone, no target; the first-repetition check runs, the identity one does not.
//! - Leave-one-out drops the input when at least 3 (`rep_pair`: 2) repetitions loaded; otherwise
//!   `nex_fallback` refuses (`error`, and always under `rep_pair`) or notes the all-reps average.
//! - Extras, each aligned onto the input: `input_alt` (repetition 1), `target_alt` (repetition 2,
//!   zeros with `target_alt_present` False on 2 repetitions), `heldout_a` (the last), `heldout_b`
//!   (repetition 1, zeros with `heldout_b_present` False on 2), the n2n stack (every other).

use super::super::core::error::{Error, Result};
use super::super::kernels::math::Real;
use super::super::kernels::repetition::phase_align;
use super::super::kernels::repetition::target::value as nex_value;
use super::super::sample::Array;
use super::super::sample::array::PlaneElem;
use super::m4raw::skip;
use super::m4raw_draw::position;
pub use super::m4raw_options::{Decision, Options, TargetMode, decide};
use num_complex::Complex;
use std::cell::RefCell;
use std::rc::Rc;

/// The loaded repetitions of one group, `(S, C, H, W)` or `(S, H, W)` each.
pub struct Reps<T> {
    pub reps: Vec<Vec<Complex<T>>>,
    pub shape: Vec<usize>,
    pub coils: Option<usize>,
    pub loaded: Vec<usize>,
    pub n_paths: usize,
    pub context: String,
    /// Positions of the `rep_pair` target and of `input_alt` (the owner's `(k + 1) % n`).
    pub pair: usize,
    pub alt: usize,
    /// Each repetition phase-aligned to the input, computed once (the target and the extras
    /// share them); filled after the last mutation (`put_first`, registration).
    aligned: RefCell<Vec<Option<Aligned<T>>>>,
}

/// One repetition phase-aligned to the input, shared by the target and the extras.
type Aligned<T> = Rc<Vec<Complex<T>>>;

/// A served k-space: the input itself (its served bytes are copied, not recomputed) or its own.
pub enum Served<T> {
    Input,
    Own(Rc<Vec<Complex<T>>>),
}

impl<T: Real + 'static> Reps<T>
where
    Complex<T>: super::super::sample::array::PlaneElem,
{
    pub fn new(
        arrays: Vec<Array<'static>>,
        loaded: Vec<usize>,
        n_paths: usize,
        context: String,
    ) -> Result<Self> {
        let shape = arrays[0].shape().to_vec();
        if arrays.iter().any(|a| a.shape() != shape.as_slice()) || !(3..=4).contains(&shape.len()) {
            return Err(Error::Value(format!(
                "[M4Raw] {context}: repetitions of unequal or non-volume shape"
            )));
        }
        // The owned buffers move; a borrowed one (none on the read path) is copied once.
        let reps: Vec<Vec<Complex<T>>> = arrays
            .into_iter()
            .map(|a| {
                let dt = a.dtype();
                let mut data = a.into_data();
                let c = <Complex<T> as PlaneElem>::peek_mut(&mut data).ok_or_else(|| {
                    Error::Type(format!(
                        "[M4Raw] {context}: repetition held as {}",
                        dt.name()
                    ))
                })?;
                Ok(std::mem::take(c).into_owned())
            })
            .collect::<Result<_>>()?;
        let coils = (shape.len() == 4).then(|| shape[1]);
        let alt = 1 % reps.len();
        Ok(Reps {
            pair: 1,
            alt,
            aligned: RefCell::new(Vec::new()),
            reps,
            shape,
            coils,
            loaded,
            n_paths,
            context,
        })
    }

    /// `(S, C, H, W)` with `C = 1` for a coil-less volume.
    pub fn shape4(&self) -> [usize; 4] {
        let s = &self.shape;
        let n = s.len();
        [s[0], self.coils.unwrap_or(1), s[n - 2], s[n - 1]]
    }

    pub fn input(&self) -> &[Complex<T>] {
        &self.reps[0]
    }

    /// Input `k` moved to the front (`_nex_target`'s reorder), `j` the `rep_pair` target.
    pub fn put_first(&mut self, k: usize, j: Option<usize>) {
        let r = self.reps.remove(k);
        self.reps.insert(0, r);
        self.pair = j.map_or(1, |j| position(j, k));
        self.alt = position((k + 1) % self.reps.len(), k);
    }

    fn aligned(&self, j: usize) -> Result<Rc<Vec<Complex<T>>>> {
        if let Some(Some(a)) = self.aligned.borrow().get(j) {
            return Ok(Rc::clone(a));
        }
        let s = self.shape4();
        let a = Rc::new(phase_align(&self.reps[j], &self.reps[0], s[2] * s[3])?);
        let mut cache = self.aligned.borrow_mut();
        let len = cache.len().max(j + 1);
        cache.resize(len, None);
        cache[j] = Some(Rc::clone(&a));
        Ok(a)
    }
}

/// The target (`None` under the n2n stack) and the repetition count a declined leave-one-out saw.
type Target<T> = (Option<Served<T>>, Option<usize>);

pub fn target<T: Real + 'static>(r: &Reps<T>, o: &Options) -> Result<Target<T>>
where
    Complex<T>: super::super::sample::array::PlaneElem,
{
    let first = r.loaded.first() == Some(&0);
    let (d, declined) = decide(r.reps.len(), first, r.n_paths, &r.context, o)?;
    let exclude = match d {
        Decision::Stack => return Ok((None, None)),
        Decision::Input => return Ok((Some(Served::Input), None)),
        Decision::Value { exclude } => exclude,
    };
    let views: Vec<&[Complex<T>]> = r.reps.iter().map(Vec::as_slice).collect();
    let value = nex_value(o.target.nex(r.pair), &views, exclude, &mut |j| r.aligned(j))?;
    Ok((Some(Served::Own(value)), declined))
}

pub struct Extras<T> {
    pub stack: Option<Vec<Rc<Vec<Complex<T>>>>>,
    pub images: Vec<(String, Rc<Vec<Complex<T>>>)>,
    /// `(after image, key, value)`: a presence flag stamped right after its image.
    pub flags: Vec<(String, String, bool)>,
}

pub fn extras<T: Real + 'static>(
    r: &Reps<T>,
    o: &Options,
    target: Option<&[Complex<T>]>,
) -> Result<Extras<T>>
where
    Complex<T>: super::super::sample::array::PlaneElem,
{
    let n = r.reps.len();
    let zeros = |len: usize| Rc::new(vec![Complex::new(T::ZERO, T::ZERO); len]);
    // Slot 0 is the served input, so a split target's stack is that input alone.
    let stack = match (o.stack, o.target.is_split()) {
        (true, true) => Some(Vec::new()),
        (true, false) => Some((1..n).map(|j| r.aligned(j)).collect::<Result<_>>()?),
        (false, _) => None,
    };
    let mut images = Vec::new();
    let mut flags = Vec::new();
    if o.alt {
        images.push(("input_alt".to_owned(), r.aligned(r.alt)?));
    }
    let mut target_alt = None;
    if o.target_alt {
        if r.loaded.len() != r.n_paths {
            return Err(skip(format!(
                "[M4Raw] {}: {} of {} repetitions loaded; all_other_reps scores against every one of them.",
                r.context,
                r.loaded.len(),
                r.n_paths
            )));
        }
        let len = target.map_or(r.reps[0].len(), <[_]>::len);
        target_alt = Some(if n >= 3 { r.aligned(2)? } else { zeros(len) });
    }
    if o.heldout {
        if n < 2 {
            return Err(Error::Value(format!(
                "[M4Raw] {}: only the input repetition loaded; emit_heldout_repetitions has nothing \
                 held out to publish.",
                r.context
            )));
        }
        let a = r.aligned(n - 1)?;
        let b = if n >= 3 {
            r.aligned(1)?
        } else {
            zeros(a.len())
        };
        images.push(("heldout_a".to_owned(), a));
        images.push(("heldout_b".to_owned(), b));
        flags.push((
            "heldout_b".to_owned(),
            "heldout_b_present".to_owned(),
            n >= 3,
        ));
    }
    if let Some(t) = target_alt {
        images.push(("target_alt".to_owned(), t));
        flags.push((
            "target_alt".to_owned(),
            "target_alt_present".to_owned(),
            n >= 3,
        ));
    }
    Ok(Extras {
        stack,
        images,
        flags,
    })
}
