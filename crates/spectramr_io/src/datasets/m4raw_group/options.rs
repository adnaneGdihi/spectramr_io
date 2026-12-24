//! M4Raw's target and extras options, and what the source decides about a group's target from the
//! loaded count alone (`_nex_target`'s skips and refusals, the leave-one-out decision). Both routes
//! read these here, so each rule has one owner; the head stages read the decision, never redo it.

use super::super::super::core::error::{Error, Result};
use super::super::super::sample::layout::PeAxis;
pub use super::super::super::sample::repetition::TargetMode;
use super::super::options::Options as Opts;
use super::draw::InputDraw;
use super::repetitions::skip;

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
        let mode = o.text("target_mode")?;
        let Some(target) = TargetMode::parse(mode) else {
            return Err(Error::Unsupported(format!("M4Raw target_mode={mode:?}")));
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
            Some(v) => Some(PeAxis::from_declared(v?, "M4Raw")? == PeAxis::H),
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

impl Options {
    /// The item serves its drawn repetition and nothing computed from the others, so only that one
    /// needs decoding (and there is nothing to register it against).
    pub fn serves_one_drawn(&self) -> bool {
        self.target == TargetMode::SameRepetition
            && !(self.stack || self.alt || self.heldout || self.target_alt)
    }
}

/// What a group's target is, decided from the loaded count and the options alone.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Decision {
    /// The n2n stack replaces the target.
    Stack,
    /// The target is the input itself.
    Input,
    /// The target is computed; `exclude`: it leaves the input out.
    Value { exclude: bool },
}

/// The skips and refusals of `_nex_target` that depend only on how many of the group's `n_paths`
/// repetitions loaded (`n`, the first link among them when `first`), and the leave-one-out
/// decision with the count a declined one saw.
pub fn decide(
    n: usize,
    first: bool,
    n_paths: usize,
    ctx: &str,
    o: &Options,
) -> Result<(Decision, Option<usize>)> {
    let exempt = o.target == TargetMode::SameRepetition || o.target.is_split();
    if o.use_repetitions && !exempt && n < 2 {
        return Err(skip(format!(
            "[M4Raw] {ctx}: only {n} of {n_paths} repetitions loaded. The NEX target would be the \
             input itself (SNR boost sqrt(1)=1.0), so the sample teaches the identity rather than \
             denoising. Fix the unreadable file(s), or set data.use_repetitions: false to declare \
             that intent."
        )));
    }
    if o.draw == InputDraw::First && !first {
        return Err(skip(format!(
            "[M4Raw] {ctx}: repetition 0 did not load, so the fixed input (repetition 0) cannot be served."
        )));
    }
    if o.stack {
        return Ok((Decision::Stack, None));
    }
    if o.target == TargetMode::SameRepetition || !(o.use_repetitions && n > 1) {
        return Ok((Decision::Input, None));
    }
    let min = o.target.loo_minimum();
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
    if o.target == TargetMode::RepPair && !exclude {
        return Err(Error::Value(
            "[M4Raw] target_mode='rep_pair' needs the input repetition's index (exclude_index) \
             so the pair never contains it."
                .into(),
        ));
    }
    Ok((Decision::Value { exclude }, declined))
}

/// The extras' count rules, after the decision (`_load_item`'s `emit_*` blocks): `target_alt`
/// needs every repetition loaded (a skip), the held-out pair two (a refusal).
pub fn extras_counts(o: &Options, (n, n_paths): (usize, usize), ctx: &str) -> Result<()> {
    if o.target_alt && n != n_paths {
        return Err(skip(format!(
            "[M4Raw] {ctx}: {n} of {n_paths} repetitions loaded; all_other_reps scores against every one of them."
        )));
    }
    if o.heldout && n < 2 {
        return Err(Error::Value(format!(
            "[M4Raw] {ctx}: only the input repetition loaded; emit_heldout_repetitions has \
             nothing held out to publish."
        )));
    }
    Ok(())
}
