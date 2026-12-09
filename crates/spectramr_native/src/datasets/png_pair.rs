//! The item of `PngPairedDataset` (`png_paired_dataset.py:85`): an LR/HR pair of PNG files and an
//! optional lesion map, each `load_grayscale_png`: Pillow's `convert("L")` luma
//! (`core::png_luma`, bitwise Pillow). The source serves the luma as read; the division by 255
//! into the plan's float is its head stage `FixedScale` (`specs_files::PNG_PAIRED_HEAD`), which the
//! item path runs on `input`, `target` and `lesion`, so no reader sees the raw luma.
//!
//! - The entry's path is the LR file (`input`); `target` and `lesion` are links.
//! - Images `(1, H, W, 1)`, identity affine; `lesion` is a `LabelMap` of the same float values
//!   (the owner's). `stem` follows as a stamp.
//!
//! Equivalence: bitwise. Peak memory: one luma image plus its float copy at a time.

use super::super::core::error::{Error, Result};
use super::super::core::png_luma::PngLuma;
use super::super::sample::{Domain, Entry as Slot, Image, Kind, Subject};
use super::family::{Family, Key};
use super::index::Entry;
use super::item::Item;
use super::options::Options;
use super::steps::{read_file, stamp};

/// `load_grayscale_png(path).unsqueeze(-1)` before its scaling: `(1, H, W, 1)` uint8 luma.
fn luma(path: &str, kind: Kind) -> Result<Slot<'static>> {
    let a = read_file::<PngLuma>(path)?;
    let (h, w) = match a.shape() {
        &[h, w] => (h, w),
        s => return Err(Error::Value(format!("{path}: luma of shape {s:?}"))),
    };
    let x = a.reshaped(&[1, h, w, 1])?;
    Image::new(x, None, kind, Domain::Image).map(Slot::Image)
}

/// `PngPairedDataset`; its precision plan is read (and refused) here and applied by the head.
pub struct PngPair;

impl Family for PngPair {
    fn parse(o: &Options<'_>) -> Result<Self> {
        o.precision()?;
        Ok(PngPair)
    }

    fn item(&self, _i: usize, e: &Entry, _key: &Key) -> Result<Item> {
        let link = |role: &str| e.links.iter().find(|(r, _)| r == role).map(|(_, p)| p);
        let target = link("target")
            .ok_or_else(|| Error::Value(format!("PNG pair entry {}: no target", e.path)))?;
        let mut slots = vec![
            ("input".to_owned(), luma(&e.path, Kind::Scalar)?),
            ("target".to_owned(), luma(target, Kind::Scalar)?),
        ];
        if let Some(lesion) = link("lesion") {
            slots.push(("lesion".to_owned(), luma(lesion, Kind::Label)?));
        }
        let mut order: Vec<String> = slots.iter().map(|(k, _)| k.clone()).collect();
        stamp(&mut slots, &mut order, &e.meta);
        Ok(Item {
            subject: Subject::new(slots)?,
            links: Vec::new(),
            order,
            plain: Vec::new(),
            notes: Vec::new(),
        })
    }
}
