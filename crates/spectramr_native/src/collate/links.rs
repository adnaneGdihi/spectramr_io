//! An item's alias structure as the collate reads it: the links `(name, of)` a dataset declares
//! (`datasets::item::Link`: `name` serves the image `of` again), checked against the subject's
//! keys, and resolved to the key each chain of links ends at (its root).
//!
//! The binding carries the links on the subject (`SubjectCore._plane_links`); the collate stacks
//! one buffer per root and hands it to every member, so it never infers aliasing from addresses.
//! A link only nominates a group: the binding stacks a member with its root only where, in every
//! sample, both keys still read the same bytes.

use super::super::core::error::{Error, Result};

/// `(name, of)` pairs: `name` serves the image `of` again.
pub type Links = Vec<(String, String)>;

/// Refuses links naming a key the subject does not hold, a key linked to itself, a name declared
/// twice, or links that form a cycle.
pub fn check(links: &[(String, String)], keys: &[String]) -> Result<()> {
    for (n, (name, of)) in links.iter().enumerate() {
        for k in [name, of] {
            if !keys.contains(k) {
                return Err(Error::Key(format!(
                    "the link {name:?} -> {of:?} names {k:?}, which the subject does not hold \
                     (keys {keys:?})"
                )));
            }
        }
        if name == of {
            return Err(Error::Value(format!(
                "the link {name:?} -> {of:?} links a key to itself"
            )));
        }
        if links[..n].iter().any(|(m, _)| m == name) {
            return Err(Error::Value(format!(
                "{name:?} is linked twice in {links:?}"
            )));
        }
    }
    roots(links).map(|_| ())
}

/// Every linked name with its root, in the links' order.
pub fn roots(links: &[(String, String)]) -> Result<Vec<(String, String)>> {
    links
        .iter()
        .map(|(name, of)| {
            let mut root = of;
            for _ in 0..=links.len() {
                match links.iter().find(|(m, _)| m == root) {
                    Some((_, next)) => root = next,
                    None => return Ok((name.clone(), root.clone())),
                }
            }
            Err(Error::Value(format!(
                "the links {links:?} form a cycle through {name:?}"
            )))
        })
        .collect()
}

/// The links every sample declares, resolved to roots (the first sample's order).
pub fn common(per_sample: &[Links]) -> Result<Vec<(String, String)>> {
    let Some((first, rest)) = per_sample.split_first() else {
        return Ok(Vec::new());
    };
    let shared: Links = first
        .iter()
        .filter(|l| rest.iter().all(|o| o.contains(l)))
        .cloned()
        .collect();
    roots(&shared)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn l(pairs: &[(&str, &str)]) -> Links {
        pairs
            .iter()
            .map(|(a, b)| (a.to_string(), b.to_string()))
            .collect()
    }

    fn keys(k: &[&str]) -> Vec<String> {
        k.iter().map(|s| s.to_string()).collect()
    }

    #[test]
    fn chains_resolve_to_the_key_they_end_at() {
        let links = l(&[("input", "kspace"), ("target", "input")]);
        assert_eq!(
            roots(&links).unwrap(),
            l(&[("input", "kspace"), ("target", "kspace")])
        );
        check(&links, &keys(&["kspace", "input", "target"])).unwrap();
    }

    #[test]
    fn a_link_naming_a_missing_key_is_refused() {
        let k = keys(&["kspace", "input"]);
        for bad in [l(&[("ghost", "kspace")]), l(&[("input", "ghost")])] {
            let e = check(&bad, &k).unwrap_err();
            assert!(
                matches!(&e, Error::Key(m) if m.contains("\"ghost\"")),
                "{e:?}"
            );
        }
    }

    #[test]
    fn self_links_duplicates_and_cycles_are_refused() {
        let k = keys(&["a", "b", "c"]);
        for bad in [
            l(&[("a", "a")]),
            l(&[("b", "a"), ("b", "c")]),
            l(&[("a", "b"), ("b", "a")]),
        ] {
            assert!(matches!(check(&bad, &k), Err(Error::Value(_))), "{bad:?}");
        }
    }

    #[test]
    fn only_links_every_sample_declares_are_common() {
        let a = l(&[("input", "kspace"), ("target", "kspace")]);
        let b = l(&[("target", "kspace")]);
        assert_eq!(common(&[a.clone(), b]).unwrap(), l(&[("target", "kspace")]));
        assert_eq!(common(&[a.clone(), a.clone()]).unwrap(), a);
        assert!(common(&[a, Links::new()]).unwrap().is_empty());
        assert!(common(&[]).unwrap().is_empty());
    }
}
