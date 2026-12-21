//! First-seen interning of split identities.

use super::super::core::error::{Error, Result};
use super::super::core::fxhash::FxMap;
use super::identity::Source;
use std::borrow::Cow;

/// Values numbered in first-seen order: `codes[i]` indexes `names`.
pub struct Interned<'a> {
    pub codes: Vec<u32>,
    pub names: Vec<&'a str>,
}

/// Numbers the distinct strings of `values` in first-seen order.
pub fn intern<'a>(values: impl Iterator<Item = &'a str>) -> Result<Interned<'a>> {
    let mut at: FxMap<&str, u32> = FxMap::default();
    at.reserve(values.size_hint().0 / 4 + 1);
    let mut names = Vec::new();
    let mut codes = Vec::with_capacity(values.size_hint().0);
    for v in values {
        let next = u32::try_from(at.len()).map_err(|_| {
            Error::Value("more than 2**32 distinct values in one column".to_owned())
        })?;
        let code = *at.entry(v).or_insert_with(|| {
            names.push(v);
            next
        });
        codes.push(code);
    }
    Ok(Interned { codes, names })
}

/// The split identity of every record, interned, plus the first record that has only a file.
pub struct Identities<'a> {
    pub ids: Interned<'a>,
    pub first_file_only: Option<usize>,
}

/// The interned identities of `who` (see [`super::identity::resolve_all`]).
pub fn identities<'w>(who: &'w [(Cow<'_, str>, Source)]) -> Result<Identities<'w>> {
    let first_file_only = who.iter().position(|w| w.1 == Source::File);
    let ids = intern(who.iter().map(|w| &*w.0))?;
    Ok(Identities {
        ids,
        first_file_only,
    })
}
