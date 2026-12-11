//! The index of a dataset: its entries in item order, built once by the Python owner of the split
//! (which passes only the records of one split) and never re-ordered here. An entry is one item:
//! the file, the leading-axis index it reads (or the whole array), the group the split keeps
//! together, the item's other files by role, the values the file gives at build time (`derived`)
//! and the values the item stamps after its images (`meta`), in the owner's order.
//!
//! `encode` is canonical (`codec`), so `digest` (blake2b-256 of those bytes, hex) identifies the
//! index for provenance and the bytes rebuild it in a worker. Peak memory: the entries.

use super::super::core::error::{Error, Result};
use super::super::core::scoped_par::{map_runs, unpinned};
use super::super::sample::Meta;
use super::codec::{Reader, Writer};
use std::collections::HashMap;
use std::hash::Hash;

const MAGIC: &[u8; 8] = b"SMRIDX01";

#[derive(Clone, Debug, PartialEq)]
pub struct Entry {
    pub path: String,
    pub slice: Option<i64>,
    pub group: String,
    pub links: Vec<(String, String)>,
    pub derived: Vec<(String, Meta)>,
    pub meta: Vec<(String, Meta)>,
}

/// Sets every entry's `derived` to `f` of the first entry with the same `key`, running `f` once
/// per distinct key, over the distinct keys in parallel (`scoped_par::map_runs` on the unpinned
/// count, so a later `set_threads` still succeeds); results land in entry order, so the index
/// bytes do not depend on the thread count.
pub fn derive_each<K, D>(entries: &mut [Entry], key: impl Fn(&Entry) -> K, f: D) -> Result<()>
where
    K: Eq + Hash,
    D: Fn(&Entry) -> Vec<(String, Meta)> + Sync,
{
    let got = map_distinct(entries, key, f)?;
    for (e, d) in entries.iter_mut().zip(got) {
        e.derived = d;
    }
    Ok(())
}

/// `f` of each entry, run once per distinct `key` (on its first entry) over the distinct keys in
/// parallel, as [`derive_each`] does; the results are in entry order.
pub fn map_distinct<K, T, D>(entries: &[Entry], key: impl Fn(&Entry) -> K, f: D) -> Result<Vec<T>>
where
    K: Eq + Hash,
    T: Clone + Send,
    D: Fn(&Entry) -> T + Sync,
{
    let mut slot: HashMap<K, usize> = HashMap::new();
    let mut first: Vec<usize> = Vec::new();
    let which: Vec<usize> = entries
        .iter()
        .enumerate()
        .map(|(i, e)| {
            *slot.entry(key(e)).or_insert_with(|| {
                first.push(i);
                first.len() - 1
            })
        })
        .collect();
    let runs = map_runs(&first, unpinned()?, |run| {
        run.iter().map(|&i| f(&entries[i])).collect::<Vec<_>>()
    });
    let got: Vec<T> = runs.into_iter().flatten().collect();
    Ok(which.into_iter().map(|w| got[w].clone()).collect())
}

impl Entry {
    pub fn new(path: String, slice: Option<i64>) -> Self {
        Entry {
            path,
            slice,
            group: String::new(),
            links: Vec::new(),
            derived: Vec::new(),
            meta: Vec::new(),
        }
    }

    pub fn link(&self, role: &str) -> Option<&str> {
        self.links
            .iter()
            .find(|(r, _)| r == role)
            .map(|(_, p)| p.as_str())
    }

    /// The derived value named `k`.
    pub fn derived(&self, k: &str) -> Option<&Meta> {
        self.derived.iter().find(|(n, _)| n == k).map(|(_, m)| m)
    }

    /// The derived float array `k`: its shape and row-major values.
    pub fn derived_floats(&self, k: &str) -> Option<(&[usize], &[f64])> {
        match self.derived(k)? {
            Meta::Floats { shape, values, .. } => Some((shape, values)),
            _ => None,
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct Index {
    /// The dataset that serves the entries (`"universal"`, ...).
    pub family: String,
    /// The options every item is produced with, as the dataset recorded them.
    pub options: Vec<(String, Meta)>,
    pub entries: Vec<Entry>,
}

impl Index {
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    pub fn entry(&self, i: usize) -> Result<&Entry> {
        self.entries.get(i).ok_or_else(|| {
            Error::Index(format!(
                "index {i} is out of range for a dataset of {} items",
                self.entries.len()
            ))
        })
    }

    pub fn option(&self, name: &str) -> Option<&Meta> {
        self.options.iter().find(|(k, _)| k == name).map(|(_, v)| v)
    }

    pub fn encode(&self) -> Vec<u8> {
        let mut w = Writer(MAGIC.to_vec());
        w.str(&self.family);
        w.pairs(&self.options, |w, m| w.meta(m));
        w.u64(self.entries.len() as u64);
        for e in &self.entries {
            w.str(&e.path);
            w.opt_i64(e.slice);
            w.str(&e.group);
            w.pairs(&e.links, |w, p| w.str(p));
            w.pairs(&e.derived, |w, m| w.meta(m));
            w.pairs(&e.meta, |w, m| w.meta(m));
        }
        w.0
    }

    pub fn decode(bytes: &[u8]) -> Result<Index> {
        let mut r = Reader::new(bytes);
        if r.take(MAGIC.len()).ok() != Some(&MAGIC[..]) {
            return Err(Error::Value(
                "not a dataset index (the magic bytes differ)".into(),
            ));
        }
        let family = r.str()?;
        let options = r.pairs(|r| r.meta())?;
        let n = r.count()?;
        let mut entries = Vec::with_capacity(n);
        for _ in 0..n {
            entries.push(Entry {
                path: r.str()?,
                slice: r.opt_i64()?,
                group: r.str()?,
                links: r.pairs(|r| r.str())?,
                derived: r.pairs(|r| r.meta())?,
                meta: r.pairs(|r| r.meta())?,
            });
        }
        r.finish()?;
        Ok(Index {
            family,
            options,
            entries,
        })
    }

    /// blake2b-256 of the canonical bytes, as lowercase hex.
    pub fn digest(&self) -> String {
        blake2b_simd::Params::new()
            .hash_length(32)
            .hash(&self.encode())
            .to_hex()
            .to_string()
    }

    /// The groups in first-seen order with their item counts (the split report's unit).
    pub fn groups(&self) -> Vec<(String, usize)> {
        let mut out: Vec<(String, usize)> = Vec::new();
        for e in &self.entries {
            match out.iter_mut().find(|(g, _)| *g == e.group) {
                Some(slot) => slot.1 += 1,
                None => out.push((e.group.clone(), 1)),
            }
        }
        out
    }
}
