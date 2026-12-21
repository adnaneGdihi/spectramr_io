//! The identity key: `str(value).strip().casefold()`, which is what `normalise_identity` of the
//! Python owner computed before the crate took over, so `Sub-01` and `sub-01` are one subject.
//! The strip and fold rules and the one casefold table are `pytext`'s; this module only borrows
//! when the key is the value itself.

use super::pytext::{casefold, py_strip};
use std::borrow::Cow;

/// True when `s` is empty once stripped.
pub fn is_blank(s: &str) -> bool {
    py_strip(s).is_empty()
}

/// `s.strip().casefold()`; borrowed when that is `s` itself.
pub fn key(s: &str) -> Cow<'_, str> {
    let t = py_strip(s);
    if t.bytes().all(|b| b.is_ascii() && !b.is_ascii_uppercase()) {
        return Cow::Borrowed(t);
    }
    let out = casefold(t);
    if out == t {
        Cow::Borrowed(t)
    } else {
        Cow::Owned(out)
    }
}

/// The identity keys of subject names a config lists, so a list matches the records it names.
pub fn keys<'a>(list: &[&'a str]) -> Vec<Cow<'a, str>> {
    list.iter().map(|s| key(s)).collect()
}

/// `&str` views of `keys`.
pub fn views<'a>(keys: &'a [Cow<'_, str>]) -> Vec<&'a str> {
    keys.iter().map(|k| &**k).collect()
}
