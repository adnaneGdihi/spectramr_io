//! The item of `PngPairedDataset` (`png_paired_dataset.py:85`): an LR/HR pair of PNG files and an
//! optional lesion map, each `load_grayscale_png`: Pillow's `convert("L")` luma
//! (`core::png_luma`, bitwise Pillow), held as the plan's float for uint8 and divided by 255.
//!
//! - The entry's path is the LR file (`input`); `target` and `lesion` are links.
//! - Images `(1, H, W, 1)`, identity affine; `lesion` is a `LabelMap` of the same float values
//!   (the owner's). `stem` follows as a stamp.
//! - Half precision divides in float32 and rounds once, as NumPy's float16 loop does.
//!
//! Equivalence: bitwise. Peak memory: one luma image plus its float copy at a time.

use super::super::core::dtype::DType;
use super::super::core::error::{Error, Result};
use super::super::core::png_luma::PngLuma;
use super::super::sample::precision::PrecisionPlan;
use super::super::sample::{Array, Domain, Entry as Slot, Image, Kind, Subject};
use super::family::{Family, Key};
use super::held::held;
use super::index::Entry;
use super::item::Item;
use super::options::Options;
use super::steps::{read_file, stamp};

/// `load_grayscale_png(path).unsqueeze(-1)`: `(1, H, W, 1)` luma / 255 in the plan's float.
fn luma(path: &str, plan: &PrecisionPlan, kind: Kind) -> Result<Slot<'static>> {
    let a = read_file::<PngLuma>(path)?;
    let (h, w) = match a.shape() {
        &[h, w] => (h, w),
        s => return Err(Error::Value(format!("{path}: luma of shape {s:?}"))),
    };
    let to = plan.as_float(a.dtype())?;
    let bytes = a.view::<u8>()?;
    let shape = [1, h, w, 1];
    let x = if to == DType::F64 {
        Array::owned(
            &shape,
            bytes.iter().map(|&v| f64::from(v) / 255.0).collect(),
        )?
    } else {
        let f: Vec<f32> = bytes.iter().map(|&v| f32::from(v) / 255.0).collect();
        held(Array::owned(&shape, f)?, to)?
    };
    Image::new(x, None, kind, Domain::Image).map(Slot::Image)
}

/// `PngPairedDataset`: the precision plan.
pub struct PngPair {
    plan: PrecisionPlan,
}

impl Family for PngPair {
    fn parse(o: &Options<'_>) -> Result<Self> {
        Ok(PngPair {
            plan: o.precision()?,
        })
    }

    fn item(&self, _i: usize, e: &Entry, _key: &Key) -> Result<Item> {
        let link = |role: &str| e.links.iter().find(|(r, _)| r == role).map(|(_, p)| p);
        let target = link("target")
            .ok_or_else(|| Error::Value(format!("PNG pair entry {}: no target", e.path)))?;
        let mut slots = vec![
            ("input".to_owned(), luma(&e.path, &self.plan, Kind::Scalar)?),
            ("target".to_owned(), luma(target, &self.plan, Kind::Scalar)?),
        ];
        if let Some(lesion) = link("lesion") {
            slots.push(("lesion".to_owned(), luma(lesion, &self.plan, Kind::Label)?));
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
