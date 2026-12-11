//! Whether a fastMRI file list may mix domains (owner ruling 2026-12-09). A file with `kspace`
//! serves k-space; one without serves `reconstruction_rss` (else `_esc`) as an image, so a list
//! holding both kinds hands one arm items of two domains. Under `refuse` (an absent option) the
//! index build refuses such a list by name; `per_file` (`data.domain.file_mix`) serves each file in
//! its own domain. The kind is read off the HDF5 metadata at index time, never per item.

use super::super::core::error::{Error, Result};
use super::super::core::hdf5::Open;
use super::super::core::hdf5_list::contains;
use super::super::core::names::{List, Names};
use std::collections::HashSet;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DomainMix {
    Refuse,
    PerFile,
}

impl DomainMix {
    pub const NAMES: [(&str, DomainMix); 2] = [
        ("refuse", DomainMix::Refuse),
        ("per_file", DomainMix::PerFile),
    ];

    const TABLE: Names<DomainMix> = Names::pairs(
        &Self::NAMES,
        "domain_mix {name:?}: one of 'refuse', 'per_file'",
        List::Plain,
    );

    pub fn parse(s: &str) -> Result<DomainMix> {
        Ok(Self::TABLE.parse(s)?)
    }
}

/// The domain a fastMRI file serves, from its dataset names.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FileDomain {
    KSpace,
    Image,
}

/// `kspace` present: k-space; else `reconstruction_rss` or `_esc`: an image; else `None` (its item
/// raises the owner's error on read, so it takes no side here).
pub fn file_domain(open: &Open) -> Option<FileDomain> {
    let has = |k: &str| contains(open, k).unwrap_or(false);
    if has("kspace") {
        Some(FileDomain::KSpace)
    } else if has("reconstruction_rss") || has("reconstruction_esc") {
        Some(FileDomain::Image)
    } else {
        None
    }
}

/// Refuses, under `Refuse`, a list whose files (each counted once) serve both domains, naming the
/// counts and the first file of each kind.
pub fn check(mix: DomainMix, files: &[(&str, Option<FileDomain>)]) -> Result<()> {
    if mix == DomainMix::PerFile {
        return Ok(());
    }
    let mut seen: HashSet<&str> = HashSet::new();
    let (mut kspace, mut image) = (Vec::new(), Vec::new());
    for &(path, d) in files {
        if !seen.insert(path) {
            continue;
        }
        match d {
            Some(FileDomain::KSpace) => kspace.push(path),
            Some(FileDomain::Image) => image.push(path),
            None => {}
        }
    }
    let (Some(k), Some(i)) = (kspace.first(), image.first()) else {
        return Ok(());
    };
    Err(Error::Value(format!(
        "universal_fastmri_h5: the file list mixes domains: {} file(s) hold `kspace` (e.g. {k}) \
         and {} hold only reconstruction_rss/_esc, served as images (e.g. {i}). Declare \
         data.domain.file_mix: per_file to serve each file in its own domain, or split the list.",
        kspace.len(),
        image.len()
    )))
}

#[cfg(test)]
#[path = "tests_domain_mix.rs"]
mod tests;
