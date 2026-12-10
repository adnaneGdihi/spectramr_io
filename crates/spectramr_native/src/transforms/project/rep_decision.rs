//! The source's decisions about one repetition group's target, as `RepetitionTarget` reads them:
//! `p_loo` (`input`, `stack`, `include`, `exclude`) and `p_pair`, each removed once read. Their
//! meaning is `sample::repetition`'s; the stage never recomputes either (NN17).

use super::super::super::core::error::{Error, Result};
use super::super::super::sample::repetition::{
    AS_INPUT, EXCLUDE, INCLUDE, LOO, PAIR, STACK, TargetMode, key,
};
use super::super::super::sample::subject::{Entry, Meta, Subject};

const STAGE: &str = "RepetitionTarget";

/// The source's target decision for one group.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Decision {
    Input,
    Stack,
    Value { exclude: bool },
}

/// `p_loo`, removed.
pub fn decision(s: &mut Subject<'_>, p: &str) -> Result<Decision> {
    let k = key(p, LOO);
    match s.remove(&k) {
        Ok(Entry::Meta(Meta::Str(t))) if t == AS_INPUT => Ok(Decision::Input),
        Ok(Entry::Meta(Meta::Str(t))) if t == STACK => Ok(Decision::Stack),
        Ok(Entry::Meta(Meta::Str(t))) if t == INCLUDE => Ok(Decision::Value { exclude: false }),
        Ok(Entry::Meta(Meta::Str(t))) if t == EXCLUDE => Ok(Decision::Value { exclude: true }),
        Ok(v) => Err(Error::Value(format!(
            "{STAGE}: {k:?} must be 'input', 'stack', 'include' or 'exclude', got {v:?}"
        ))),
        Err(_) => Err(Error::Value(format!(
            "{STAGE}: the group {p:?} was served without its target decision {k:?}"
        ))),
    }
}

/// `p_pair`, removed: served exactly under `rep_pair`, checked against the `n` served repetitions
/// when the target is computed (`used`). Another mode's target needs no pair (1 is returned).
pub fn pair(s: &mut Subject<'_>, p: &str, mode: TargetMode, n: usize, used: bool) -> Result<usize> {
    let k = key(p, PAIR);
    let got = if s.contains(&k) {
        Some(s.remove(&k)?)
    } else {
        None
    };
    match (mode == TargetMode::RepPair, got) {
        (false, None) => Ok(1),
        (false, Some(_)) => Err(Error::Value(format!(
            "{STAGE}: {k:?} was served under target_mode={mode:?}, which has no pair"
        ))),
        (true, None) => Err(Error::Value(format!(
            "{STAGE}: the group {p:?} was served under rep_pair without {k:?}"
        ))),
        (true, Some(Entry::Meta(Meta::Int(j)))) if !used || (1..n as i64).contains(&j) => {
            Ok(j as usize)
        }
        (true, Some(v)) => Err(Error::Value(format!(
            "{STAGE}: {k:?} must be a served position in 1..{n}, got {v:?}"
        ))),
    }
}
