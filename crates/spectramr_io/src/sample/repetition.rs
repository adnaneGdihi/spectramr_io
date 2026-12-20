//! The vocabulary a repetition group shares between the source that serves it and the head stages
//! that compute from it: the NEX target modes, and the private keys of a group served under the
//! prefix `p` (a private name, leading underscore) and removed by their last consumer.
//!
//! A group `p` is `p` itself, the loaded repetitions stacked `(N S, C, H, W)` complex in load
//! order (`C = 1` for files without a coil axis), with:
//! - `p_order` (ints): the `N` load positions in served order, the input first;
//! - `p_pair` (int, under `rep_pair` only): the served position of the `rep_pair` target;
//! - `p_loo` (str): the source's target decision (`m4raw_options::decide`), which also notes a
//!   declined leave-one-out: `"input"` (the target is the input), `"stack"` (the n2n stack
//!   replaces the target), else a computed target that leaves the input out (`"exclude"`) or
//!   keeps it (`"include"`);
//! - `p_context` (str): the owner's repetition context, for error texts;
//! - registration, served only for `N >= 2` under `nex_registration`: `p_shifts` (`(N, 2)` floats,
//!   the store's, in load order), or `p_files` (one file token per repetition, `None` when the file
//!   could not be identified) and, on a slice entry, `p_window` (the registration slices,
//!   `(N S_w, C, H, W)` complex);
//! - written by `RepetitionTarget` for a later head: `p_input`, `p_target` (`(S, C, H, W)`),
//!   except for the group it serves under public names.

use super::super::kernels::repetition::target::Nex;

/// The NEX target, `target_mode`.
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
    /// The mode `text` names, `None` when it names none.
    pub fn parse(text: &str) -> Option<TargetMode> {
        Some(match text {
            "complex_mean" => TargetMode::ComplexMean,
            "phase_aligned_mean" => TargetMode::PhaseAlignedMean,
            "rep_pair" => TargetMode::RepPair,
            "same_repetition" => TargetMode::SameRepetition,
            "r2r" => TargetMode::R2r,
            "nullspace_r2r" => TargetMode::NullspaceR2r,
            _ => return None,
        })
    }

    /// The owner's name of the mode, as `parse` reads it.
    pub fn name(self) -> &'static str {
        match self {
            TargetMode::ComplexMean => "complex_mean",
            TargetMode::PhaseAlignedMean => "phase_aligned_mean",
            TargetMode::RepPair => "rep_pair",
            TargetMode::SameRepetition => "same_repetition",
            TargetMode::R2r => "r2r",
            TargetMode::NullspaceR2r => "nullspace_r2r",
        }
    }

    /// `_SINGLE_REP_SPLIT_MODES`: input and target are two halves of one repetition.
    pub fn is_split(self) -> bool {
        matches!(self, TargetMode::R2r | TargetMode::NullspaceR2r)
    }

    /// The repetitions a leave-one-out target needs loaded (`rep_pair`: 2, else 3).
    pub fn loo_minimum(self) -> usize {
        if self == TargetMode::RepPair { 2 } else { 3 }
    }

    /// The value a computed target takes, `pair` the served position of a `rep_pair` target.
    pub fn nex(self, pair: usize) -> Nex {
        match self {
            TargetMode::RepPair => Nex::Pair(pair),
            TargetMode::ComplexMean => Nex::Mean,
            _ => Nex::AlignedMean,
        }
    }
}

pub const ORDER: &str = "_order";
pub const PAIR: &str = "_pair";
pub const LOO: &str = "_loo";
pub const CONTEXT: &str = "_context";
pub const SHIFTS: &str = "_shifts";
pub const FILES: &str = "_files";
pub const WINDOW: &str = "_window";
pub const INPUT: &str = "_input";
pub const TARGET: &str = "_target";
/// `p_loo`'s values.
pub const EXCLUDE: &str = "exclude";
pub const INCLUDE: &str = "include";
pub const AS_INPUT: &str = "input";
pub const STACK: &str = "stack";

/// What a registration stage keeps, read by the source that would serve its window: whether the
/// shifts of `tokens` (the loaded files' identities in load order) on the window route are held,
/// so a hit skips the read. Read-only: the stage owns what it keeps.
pub trait KnownShifts: Send + Sync {
    fn known(&self, tokens: &[Option<String>]) -> bool;
}

/// A stage's [`KnownShifts`], shared with its source (`plan::heads::bind`).
pub type Known = std::sync::Arc<dyn KnownShifts>;

/// Group `prefix`'s key with `suffix`.
pub fn key(prefix: &str, suffix: &str) -> String {
    format!("{prefix}{suffix}")
}
