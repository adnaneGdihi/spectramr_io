//! The NEX target and the extra repetitions of an M4Raw item, input fixed at repetition 0
//! (`_nex_target`, `_average_reps`, `_in_input_frame` and the `emit_*` blocks of `_load_item`).
//!
//! - `complex_mean`: the mean of the kept repetitions (`nex::mean`); `phase_aligned_mean`: the
//!   mean of each aligned onto the input (`nex::phase_align`); `rep_pair`: repetition 1 aligned
//!   onto the input; `same_repetition`, `use_repetitions=False` or one repetition: repetition 0.
//! - `r2r`, `nullspace_r2r` (`m4raw_split`): both halves come from the input repetition; here
//!   only the owner's first-repetition check runs, the identity refusal does not.
//! - Leave-one-out drops the input when at least 3 (`rep_pair`: 2) repetitions loaded; otherwise
//!   `nex_fallback` refuses (`error`, and always under `rep_pair`) or notes the all-reps average.
//! - Extras, each aligned onto the input: `input_alt` (repetition 1), `target_alt` (repetition 2,
//!   zeros with `target_alt_present` False on 2 repetitions), `heldout_a` (the last), `heldout_b`
//!   (repetition 1, zeros with `heldout_b_present` False on 2), the n2n stack (every other).

use super::super::core::error::{Error, Result};
use super::super::kernels::math::Real;
use super::super::sample::Array;
use super::super::sample::array::PlaneElem;
use super::super::sample::layout::PeAxis;
use super::m4raw::skip;
use super::m4raw_draw::{InputDraw, position};
use super::nex::{mean, phase_align};
use super::options::Options as Opts;
use num_complex::Complex;
use std::cell::RefCell;
use std::rc::Rc;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TargetMode {
    ComplexMean,
    PhaseAlignedMean,
    RepPair,
    SameRepetition,
    R2r,
    NullspaceR2r,
}

impl TargetMode {
    /// `_SINGLE_REP_SPLIT_MODES`: input and target are two halves of one repetition.
    pub fn is_split(self) -> bool {
        matches!(self, TargetMode::R2r | TargetMode::NullspaceR2r)
    }
}

#[derive(Clone, Copy, Debug)]
pub struct Options {
    pub use_repetitions: bool,
    pub target: TargetMode,
    pub loo: bool,
    pub fallback_all_reps: bool,
    pub rss: bool,
    pub alt: bool,
    pub heldout: bool,
    pub target_alt: bool,
    pub stack: bool,
    pub draw: InputDraw,
    /// `phase_encode_axis` under `rss` (given only then): `true` for -1, `false` for -2.
    pub pe_last: Option<bool>,
    /// Maps from the coil-map store (`coil_maps`, given only when a root is declared).
    pub coil_maps: bool,
    /// `nex_registration: translation`, from the shift store or, under `estimate`, estimated.
    pub registration: bool,
    /// `nex_shifts: estimate`: no store is declared, so the shifts are estimated per group.
    pub estimate: bool,
}

impl Options {
    pub fn parse(o: &Opts<'_>) -> Result<Options> {
        let target = match o.text("target_mode")? {
            "complex_mean" => TargetMode::ComplexMean,
            "phase_aligned_mean" => TargetMode::PhaseAlignedMean,
            "rep_pair" => TargetMode::RepPair,
            "same_repetition" => TargetMode::SameRepetition,
            "r2r" => TargetMode::R2r,
            "nullspace_r2r" => TargetMode::NullspaceR2r,
            m => return Err(Error::Unsupported(format!("M4Raw target_mode={m:?}"))),
        };
        let rss = match o.text("coil_processing_mode")? {
            "rss" => true,
            "none" | "flatten" => false,
            m => {
                return Err(Error::Unsupported(format!(
                    "M4Raw coil_processing_mode={m:?}"
                )));
            }
        };
        let fallback_all_reps = match o.text("nex_fallback")? {
            "all_reps" => true,
            "error" => false,
            m => {
                return Err(Error::Value(format!(
                    "M4Raw nex_fallback={m:?}: 'error' or 'all_reps'"
                )));
            }
        };
        let draw = InputDraw::parse(o, target)?;
        let pe_last = match o
            .given("phase_encode_axis")
            .then(|| o.maybe_int("phase_encode_axis"))
        {
            None => None,
            Some(v) => match v? {
                Some(i) => Some(
                    PeAxis::from_int(i).map_err(|e| Error::Value(format!("M4Raw {e}")))?
                        == PeAxis::H,
                ),
                None => {
                    return Err(Error::Value(
                        "M4Raw phase_encode_axis=None: -1 or -2".to_owned(),
                    ));
                }
            },
        };
        let registration = if o.given("nex_registration") {
            match o.text("nex_registration")? {
                "translation" => true,
                m => return Err(Error::Unsupported(format!("M4Raw nex_registration={m:?}"))),
            }
        } else {
            false
        };
        let estimate = match o.given("nex_shifts").then(|| o.text("nex_shifts")) {
            None => false,
            Some(v) => match v? {
                "estimate" => true,
                m => return Err(Error::Unsupported(format!("M4Raw nex_shifts={m:?}"))),
            },
        };
        if estimate && !registration {
            return Err(Error::Value(
                "M4Raw nex_shifts='estimate' needs nex_registration: translation".into(),
            ));
        }
        Ok(Options {
            estimate,
            draw,
            pe_last,
            registration,
            coil_maps: o.given("coil_maps") && o.flag("coil_maps")?,
            use_repetitions: o.flag("use_repetitions")?,
            target,
            loo: o.flag("nex_target_exclude_input")?,
            fallback_all_reps,
            rss,
            alt: o.flag("emit_alternate_input")?,
            heldout: o.flag("emit_heldout_repetitions")?,
            target_alt: o.flag("emit_target_alt")?,
            stack: o.flag("repetition_stack")?,
        })
    }
}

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
    let n = r.reps.len();
    let ctx = &r.context;
    let exempt = o.target == TargetMode::SameRepetition || o.target.is_split();
    if o.use_repetitions && !exempt && n < 2 {
        return Err(skip(format!(
            "[M4Raw] {ctx}: only {n} of {} repetitions loaded. The NEX target would be the input \
             itself (SNR boost sqrt(1)=1.0), so the sample teaches the identity rather than \
             denoising. Fix the unreadable file(s), or set data.use_repetitions: false to declare \
             that intent.",
            r.n_paths
        )));
    }
    if o.draw == InputDraw::First && r.loaded.first() != Some(&0) {
        return Err(skip(format!(
            "[M4Raw] {ctx}: repetition 0 did not load, so the fixed input (repetition 0) cannot be served."
        )));
    }
    // A split's halves are made by `m4raw_split` after these checks.
    if o.stack || o.target.is_split() {
        return Ok((None, None));
    }
    if o.target == TargetMode::SameRepetition || !(o.use_repetitions && n > 1) {
        return Ok((Some(Served::Input), None));
    }
    let min = if o.target == TargetMode::RepPair {
        2
    } else {
        3
    };
    let exclude = o.loo && n >= min;
    let mut declined = None;
    if o.loo && !exclude {
        if !o.fallback_all_reps || o.target == TargetMode::RepPair {
            return Err(Error::Value(format!(
                "[M4Raw] {ctx}: leave-one-out NEX target requested but only {n} repetition(s) \
                 loaded (needs >= {min}); data.nex_fallback='error' refuses the correlated \
                 all-reps reference. Declare data.nex_fallback: all_reps to accept it."
            )));
        }
        declined = Some(n);
    }
    let kept = if exclude { 1..n } else { 0..n };
    let value = match o.target {
        TargetMode::RepPair if !exclude => {
            return Err(Error::Value(
                "[M4Raw] target_mode='rep_pair' needs the input repetition's index (exclude_index) \
                 so the pair never contains it."
                    .into(),
            ));
        }
        TargetMode::RepPair => r.aligned(r.pair)?,
        TargetMode::ComplexMean if kept.len() == 1 => Rc::new(r.reps[kept.start].clone()),
        TargetMode::ComplexMean => {
            let views: Vec<&[Complex<T>]> = kept.map(|j| r.reps[j].as_slice()).collect();
            Rc::new(mean(&views)?)
        }
        _ => {
            let aligned = kept.map(|j| r.aligned(j)).collect::<Result<Vec<_>>>()?;
            Rc::new(mean(
                &aligned.iter().map(|a| a.as_slice()).collect::<Vec<_>>(),
            )?)
        }
    };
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
    let stack = if o.stack && !o.target.is_split() {
        Some((1..n).map(|j| r.aligned(j)).collect::<Result<_>>()?)
    } else {
        None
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
