//! `UnpairedDomainDataset` (`unpaired_domain_pair.py`), member `unpaired` of the `volume` kind
//! (old name `unpaired_domain`): domain A is the
//! entries of group `a` (each record's primary volume), domain B those of group `b` (each record's
//! target volume), A before B, both pools built by the owner's `_build_pools` in the shell. Item
//! `i` walks A from `i % len(A)`; per attempt it reads A, draws one B uniformly and reads it,
//! both whole through row 5's `NiftiImages` read (`NiftiStrategy.load`); a NaN in either moves A
//! on by one and draws again, up to `max_skip_attempts`, then raises the owner's error. The
//! owner's NaN warnings of the skipped attempts travel as the item's notes.
//!
//! The B draw is keyed on (scope root, pass, item `i`) as the plane's other keyed draws are
//! (`m4raw_group::draw::stream`), op `unpaired.domain_b`, draw `k` = attempt `k`: Philox through
//! `rng::Stream`, so distribution-equal to the owner's `random.Random(worker seed)` only. No
//! draw scope raises. The item serves `input` (A) and `target` (B) plus the pool positions
//! `a_entry` and `b_entry` for the shell; equivalence given the draw: bitwise.

use super::super::core::error::{Error, Result};
use super::super::rng::scope::{DrawKey, DrawScope};
use super::super::sample::{Array, Domain, Entry as Slot, Image, Kind, Meta, Subject};
use super::family::{Family, Key};
use super::index::{Entry, Index};
use super::item::Item;
use super::nifti_volume::{NiftiImages, nan_count};
use super::options::Options;

pub const OP_DOMAIN_B: &str = "unpaired.domain_b";

pub struct Unpaired {
    images: NiftiImages,
    max_skip_attempts: usize,
}

/// The owner's builder warning for a NaN in a loaded volume, `None` without one.
fn nan_note(x: &Array<'_>, path: &str) -> Result<Option<String>> {
    let n = nan_count(x)?;
    Ok((n > 0).then(|| {
        format!(
            "[DATA CORRUPTION] NaN detected in loaded input: {path}\n  NaN count: {n}/{}\n  \
             Sample will be skipped by dataset (if skip_nan_samples=True)",
            x.shape().iter().product::<usize>()
        )
    }))
}

impl Family for Unpaired {
    fn parse(o: &Options<'_>) -> Result<Self> {
        let max = o.int("max_skip_attempts")?;
        let max_skip_attempts = usize::try_from(max).map_err(|_| {
            Error::Value(format!(
                "unpaired_domain max_skip_attempts must be >= 0, got {max}"
            ))
        })?;
        Ok(Unpaired {
            images: NiftiImages::volumes(o.precision()?),
            max_skip_attempts,
        })
    }

    fn draws(&self) -> bool {
        true
    }

    fn item(&self, i: usize, _e: &Entry, _key: &Key) -> Result<Item> {
        Err(Error::Runtime(format!(
            "unpaired_domain item {i} needs both pools; it is served through item_at"
        )))
    }

    fn item_at(&self, index: &Index, i: usize, key: &Key) -> Result<Item> {
        let entries = &index.entries;
        let na = entries.partition_point(|e| e.group == "a");
        let nb = entries.len() - na;
        if na == 0 || nb == 0 || entries[na..].iter().any(|e| e.group != "b") {
            return Err(Error::Value(format!(
                "unpaired_domain needs the A entries (group 'a') then the B entries (group 'b'); \
                 got {na} A and {nb} other entries"
            )));
        }
        if i >= na {
            return Err(Error::Index(format!(
                "index {i} is out of range for {na} domain-A items"
            )));
        }
        let keyed = key.clone().map(|k| DrawKey {
            root: k.root,
            pass: k.pass,
            sample: i.to_string(),
        });
        let mut ctx = DrawScope::new(keyed, 0);
        let mut a = i % na;
        let mut notes = Vec::new();
        for _ in 0..self.max_skip_attempts {
            let ea = &entries[a];
            let x = self.images.read(&ea.path, "input")?;
            let mut drawn = [0u64; 1];
            ctx.stream(OP_DOMAIN_B)?
                .fill_below(nb as u64, 0, &mut drawn)?;
            let b = drawn[0] as usize;
            let eb = &entries[na + b];
            let y = self.images.read(&eb.path, "input")?;
            let before = notes.len();
            notes.extend(
                [nan_note(&x, &ea.path)?, nan_note(&y, &eb.path)?]
                    .into_iter()
                    .flatten(),
            );
            if notes.len() == before {
                let image = |z: Array<'static>| -> Result<Slot<'static>> {
                    Image::new(z, None, Kind::Scalar, Domain::Image).map(Slot::Image)
                };
                let slots = vec![
                    ("input".to_owned(), image(x)?),
                    ("target".to_owned(), image(y)?),
                    ("a_entry".to_owned(), Slot::Meta(Meta::Int(a as i64))),
                    ("b_entry".to_owned(), Slot::Meta(Meta::Int(b as i64))),
                ];
                let order = slots.iter().map(|(k, _)| k.clone()).collect();
                return Ok(Item {
                    subject: Subject::new(slots)?,
                    links: Vec::new(),
                    order,
                    plain: ["a_entry", "b_entry"].map(String::from).to_vec(),
                    notes,
                });
            }
            a = (a + 1) % na;
        }
        Err(Error::Runtime(format!(
            "no NaN-free unpaired draw after {} attempts",
            self.max_skip_attempts
        )))
    }
}
