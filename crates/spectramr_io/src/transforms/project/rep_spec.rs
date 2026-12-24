//! `ComplementaryRepMasking`'s typed build (the shell's `_plane_options`; the constructor checks
//! are `checks_c`'s) and its replayed per-slice draws: a list of dicts of `perm1`, `perm2` (ints),
//! `m1` and `again` (bool masks, nested lists flattened in row-major order), each absent or `None`.

use super::super::super::core::error::Error;
use super::super::super::core::meta::Meta;
use super::super::super::core::refusal::{Class, Refusal};
use super::super::super::masks::rep::Mode;
use super::super::super::masks::rep_draw::{Given, Pattern};
use super::super::super::masks::rep_partial::{NAME, Partial};
use super::super::super::rng::replay::Replayed;
use super::super::super::sample::args::{Args, Opt, Spec, Ty, number_of};
use super::super::stage::StageSpec;
use super::rep_masking::ComplementaryRepMasking;

pub(super) const TAG: &str = "ComplementaryRepMasking";

/// The pattern a caller names: a name, or the block `{name: partial_fourier, fraction, side}`.
pub(super) fn pattern_of(m: &Meta) -> Result<(Pattern, String), Error> {
    const BLOCK: &str = "{name: partial_fourier, fraction, side}";
    let bad = |why: String| Error::Value(format!("complementary_rep_masking: {why}"));
    let kv = match m {
        Meta::Str(s) if s == NAME => {
            return Err(bad(format!("pattern '{NAME}' is given as {BLOCK}.")));
        }
        Meta::Str(s) => return Pattern::parse(s),
        Meta::Map(kv) => kv,
        m => return Err(bad(format!("pattern is a name or {BLOCK}, got {m:?}."))),
    };
    let get = |k: &str| kv.iter().find(|(n, _)| n == k).map(|(_, v)| v);
    let named = matches!(get("name"), Some(Meta::Str(s)) if s == NAME);
    match (get("fraction"), get("side")) {
        (Some(f), Some(Meta::Str(side))) if named && kv.len() == 3 => {
            let fraction =
                number_of(f).ok_or_else(|| bad(format!("fraction {f:?} is no number.")))?;
            Ok((Pattern::Partial(Partial::new(fraction, side)?), NAME.into()))
        }
        _ => Err(bad(format!("a pattern block is {BLOCK}, got {kv:?}."))),
    }
}

impl StageSpec for ComplementaryRepMasking {
    const SPEC: Spec = Spec {
        name: TAG,
        options: &[
            Opt::required("acceleration", Ty::Number),
            Opt::required("center_fraction", Ty::Number),
            Opt::required("mode", Ty::Text),
            Opt::required("seed", Ty::Int),
            Opt::required("pattern", Ty::Any),
        ],
    };

    /// The binding's reads in its order: the pattern, then the mode, both refused as `ValueError`.
    fn build(a: &Args<'_>) -> Result<Self, Refusal> {
        let value = |e: Error| Refusal::owner(Class::Value, e.to_string());
        let (pattern, pattern_name) = pattern_of(a.value("pattern")?).map_err(value)?;
        let mode = Mode::parse(a.text("mode")?).map_err(value)?;
        let acceleration = a.number("acceleration")?;
        pattern.check(mode, acceleration).map_err(value)?;
        Ok(ComplementaryRepMasking {
            acceleration,
            center_fraction: a.number("center_fraction")?,
            mode,
            seed: a.int("seed")?,
            pattern,
            pattern_name,
        })
    }
}

/// A bool mask's values in row-major order, however deeply listed.
fn flat_bools(m: &Meta, out: &mut Vec<u8>) -> Option<()> {
    match m {
        Meta::Bool(b) => out.push(u8::from(*b)),
        Meta::List(l) | Meta::Tuple(l) => l.iter().try_for_each(|e| flat_bools(e, out))?,
        _ => return None,
    }
    Some(())
}

fn mask(m: Option<&Meta>) -> Option<Option<Vec<u8>>> {
    match m {
        None | Some(Meta::None) => Some(None),
        Some(m) => {
            let mut out = Vec::new();
            flat_bools(m, &mut out)?;
            Some(Some(out))
        }
    }
}

fn perm(m: Option<&Meta>) -> Option<Vec<i64>> {
    match m {
        None | Some(Meta::None) => Some(Vec::new()),
        Some(m) => Vec::<i64>::read(m),
    }
}

impl Replayed for Given {
    fn want() -> String {
        "a dict of perm1, perm2, m1 and again".into()
    }

    fn read(m: &Meta) -> Option<Self> {
        let Meta::Map(kv) = m else { return None };
        let names = ["perm1", "perm2", "m1", "again"];
        if kv.iter().any(|(k, _)| !names.contains(&k.as_str())) {
            return None;
        }
        let get = |k: &str| kv.iter().find(|(n, _)| n == k).map(|(_, v)| v);
        Some(Given {
            perm1: perm(get("perm1"))?,
            perm2: perm(get("perm2"))?,
            m1: mask(get("m1"))?,
            again: mask(get("again"))?,
        })
    }
}
