//! The identity key: `str(value).strip().casefold()`, which is what `normalise_identity` of the
//! Python owner computed before the crate took over, so `Sub-01` and `sub-01` are one subject.
//!
//! Per character, casefold is the lowercase mapping except for the code points in
//! `casefold.txt` (`ß` to `ss`, the final sigma, the Greek and Cherokee variants, the
//! ligatures); that file was generated from CPython 3.12 (Unicode 15.0). Pinned difference: a
//! code point Unicode added after 15.0 folds to Rust's lowercase, which CPython 3.12 does not
//! know: 75 code points, all unassigned in CPython 3.12's Unicode 15.0 (swept against it over
//! every scalar value, 2026-12-21; e.g. U+1C89, U+A7CB, U+10D50..U+10D65), so an identity key
//! holding one folds here and not in Python.

use std::borrow::Cow;
use std::sync::OnceLock;

type Table = Vec<(char, Vec<char>)>;

fn exceptions() -> &'static Table {
    static TABLE: OnceLock<Table> = OnceLock::new();
    TABLE.get_or_init(|| {
        let chars = |s: &str| -> Vec<char> {
            s.split(' ')
                .filter_map(|h| u32::from_str_radix(h, 16).ok().and_then(char::from_u32))
                .collect()
        };
        let mut rows: Table = include_str!("casefold.txt")
            .lines()
            .filter(|l| !l.starts_with('#'))
            .filter_map(|l| l.split_once(';'))
            .filter_map(|(c, f)| Some((*chars(c).first()?, chars(f))))
            .collect();
        rows.sort_unstable_by_key(|r| r.0);
        rows
    })
}

/// `str.isspace`: the Unicode White_Space characters and the four ASCII separators 0x1c-0x1f.
fn is_space(c: char) -> bool {
    c.is_whitespace() || ('\u{1c}'..='\u{1f}').contains(&c)
}

/// True when `s` is empty once stripped.
pub fn is_blank(s: &str) -> bool {
    s.chars().all(is_space)
}

fn fold_into(out: &mut String, c: char) {
    let table = exceptions();
    match table.binary_search_by_key(&c, |r| r.0) {
        Ok(i) => out.extend(&table[i].1),
        Err(_) => out.extend(c.to_lowercase()),
    }
}

/// `s.strip().casefold()`; borrowed when that is `s` itself.
pub fn key(s: &str) -> Cow<'_, str> {
    let t = s.trim_matches(is_space);
    if t.bytes().all(|b| b.is_ascii() && !b.is_ascii_uppercase()) {
        return Cow::Borrowed(t);
    }
    let mut out = String::with_capacity(t.len());
    t.chars().for_each(|c| fold_into(&mut out, c));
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
