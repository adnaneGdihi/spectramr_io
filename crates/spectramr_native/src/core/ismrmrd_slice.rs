//! One slice of an ISMRMRD read: the kept acquisitions whose `idx.slice` is `k`, the unit the
//! `ismrmrd` source serves one item for. A slice is one image, so its acquisitions may differ only
//! in their encode steps and segment (interleaves of one image); a slice that holds acquisitions
//! of several averages, contrasts, phases, repetitions or sets is a series, which no item sums
//! into one adjoint: refused by name. Costs nothing beyond the head table `open_with` parses.

use super::error::{Error, Result};
use super::ismrmrd::Ismrmrd;
use super::ismrmrd_head::{Acq, IDX_NAMES};
use super::select::{out_shape, resolve};
use std::collections::BTreeMap;

/// `idx.slice` in [`IDX_NAMES`].
const SLICE: usize = 3;
/// The `idx` fields every acquisition of one slice shares: average, contrast, phase, repetition,
/// set.
const SHARED: [usize; 5] = [2, 4, 5, 6, 7];

impl Ismrmrd {
    /// The XML header and the trajectory dimensions, off the head table already parsed.
    pub fn header(&self) -> (&str, usize) {
        (&self.xml, self.geom.2)
    }

    /// The distinct `idx.slice` of the kept acquisitions, ascending; refused when one slice's
    /// acquisitions differ in a [`SHARED`] field.
    pub fn slices(&self, path: &str) -> Result<Vec<u16>> {
        let mut first: BTreeMap<u16, &Acq> = BTreeMap::new();
        for a in &self.kept {
            let f = *first.entry(a.idx[SLICE]).or_insert(a);
            if let Some(&k) = SHARED.iter().find(|&&k| a.idx[k] != f.idx[k]) {
                return Err(Error::Value(format!(
                    "ismrmrd: {path} slice {} holds acquisitions of {} {} and {}: an item is one \
                     image, and a series is not summed into one",
                    a.idx[SLICE], IDX_NAMES[k], f.idx[k], a.idx[k]
                )));
            }
        }
        Ok(first.into_keys().collect())
    }

    /// The read narrowed to slice `k`'s acquisitions, whole; a file without one is refused.
    pub fn keep_slice(mut self, k: u16, path: &str) -> Result<Self> {
        self.slices(path)?;
        self.kept.retain(|a| a.idx[SLICE] == k);
        if self.kept.is_empty() {
            return Err(Error::Value(format!(
                "ismrmrd: {path} has no acquisition of slice {k}"
            )));
        }
        let (nc, ns, _) = self.geom;
        self.dims = resolve(&[], &[self.kept.len(), nc, ns])?;
        self.shape = out_shape(&self.dims);
        Ok(self)
    }
}
