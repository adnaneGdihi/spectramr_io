//! The item of `SliceDataset` (`slice_dataset.py:80`): one `.npy` file of shape `(2, H, W)`,
//! channel 0 the ULF input and channel 1 the HF target. The stamps (contrast, its index, subject,
//! slice number, file id) come from the file name in the shell, through the owner's parse.
//!
//! - The file is read whole (`core::npy`) and checked to be `(2, H, W)`, with the owner's text.
//! - `_hold_real` then `as_float` is one cast to the plan's float for the stored dtype
//!   (`held::as_float`; integers included).
//! - `input`, `target`: `(1, H, W, 1)` scalar images, identity affine; the stamps follow in the
//!   owner's order, `slice_num` as a Python int.
//!
//! Equivalence: bitwise (a cast and a copy). Peak memory: the file's array plus its float copy.

use super::super::core::error::{Error, Result};
use super::super::core::npy::Npy;
use super::super::sample::precision::PrecisionPlan;
use super::super::sample::pyrepr;
use super::super::sample::{Array, Domain, Entry as Slot, Image, Kind, Subject};
use super::family::{Family, Key};
use super::held::as_float;
use super::index::Entry;
use super::item::Item;
use super::options::Options;
use super::steps::{read_file, stamp};

/// The `c`-th of `n` equal leading-axis blocks of `a`, as an array of `shape`.
pub(super) fn block(
    a: &Array<'static>,
    c: usize,
    n: usize,
    shape: &[usize],
) -> Result<Slot<'static>> {
    let data = a.bytes();
    let len = data.len() / n;
    let mut v = Array::zeros_of(a.dtype(), shape)?;
    v.bytes_mut()?
        .copy_from_slice(&data[c * len..(c + 1) * len]);
    Image::new(v, None, Kind::Scalar, Domain::Image).map(Slot::Image)
}

/// `SliceDataset`: the precision plan.
pub struct SliceNpy {
    plan: PrecisionPlan,
}

impl Family for SliceNpy {
    fn parse(o: &Options<'_>) -> Result<Self> {
        Ok(SliceNpy {
            plan: o.precision()?,
        })
    }

    fn item(&self, _i: usize, e: &Entry, _key: &Key) -> Result<Item> {
        let a = read_file::<Npy>(&e.path)?;
        let sh = a.shape().to_vec();
        if sh.len() != 3 || sh[0] != 2 {
            return Err(Error::Value(format!(
                "Expected shape [2, H, W], got {} for {}",
                pyrepr::shape(&sh),
                e.path
            )));
        }
        let x = as_float(a, &self.plan)?;
        let one = [1, sh[1], sh[2], 1];
        let mut slots = vec![
            ("input".to_owned(), block(&x, 0, 2, &one)?),
            ("target".to_owned(), block(&x, 1, 2, &one)?),
        ];
        let mut order = vec!["input".to_owned(), "target".to_owned()];
        stamp(&mut slots, &mut order, &e.meta);
        Ok(Item {
            subject: Subject::new(slots)?,
            links: Vec::new(),
            order,
            plain: vec!["slice_num".into()],
            notes: Vec::new(),
        })
    }
}
