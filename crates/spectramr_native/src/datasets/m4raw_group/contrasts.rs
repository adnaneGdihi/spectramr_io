//! The item of `M4RawTripletDataset` (`m4raw_triplet_dataset.py:128`): one valid slice of a
//! registered subject. The owner's constructor stays Python (headers, the noise fit, the
//! exclusions); each entry links the subject's T1, T2 and FLAIR files (`series`) and carries each
//! one's `sqrt(sigma2)` and `sqrt(nex)` as derived values.
//!
//! - Per series: the slice of `kspace` held as complex (`held_kspace`), served as the private
//!   k-space `specs_m4raw::CONTRASTS[j]` `(C_j, H, W, 1)`; the roots as the private stamps
//!   `SIGMA_ROOT`, `NEX_ROOT`. The heads (`specs_m4raw`) make the noise-unit RSS, `input`
//!   `(3, H, W, 1)` as float, `target` as its own copy (the owner's `x.clone()`), and the views.
//! - Views (`ContrastiveViews`): a fixed rotation `(i % 3, i % 3 + 1)`, or a pair drawn uniformly
//!   over the 6 ordered pairs, keyed on the draw scope's root and pass and the item (the owner
//!   draws from torch's global generator: distribution-only), served as the private `VIEW_PAIR`;
//!   the contrast ids int64 here, the views by the head, all before `subject_index`.
//!
//! Peak memory: the three series' k-space slices (all read before any is served, so a read error
//! raises before any work).

use super::super::super::core::error::{Error, Result};
use super::super::super::sample::precision::PrecisionPlan;
use super::super::super::sample::{Array, Domain, Entry as Slot, Image, Kind, Meta, Subject};
use super::super::family::Key;
use super::super::held::held_kspace;
use super::super::index::Entry;
use super::super::item::Item;
use super::super::options::Options;
use super::super::specs_m4raw::{CONTRASTS, NEX_ROOT, SIGMA_ROOT, VIEW_PAIR};
use super::super::steps::{insert_before, read, stamp};
use super::draw::drawn_pair;

/// `ContrastiveViews`: none, the validation rotation, or a draw per item; the series' ids.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Views {
    None,
    Fixed([i64; 3]),
    Drawn([i64; 3]),
}

pub const OP_VIEWS: &str = "m4raw_triplet.views";

fn floats(e: &Entry, k: &str) -> Result<Meta> {
    match e.derived(k) {
        Some(Meta::Floats { values, .. }) if values.len() == 3 => Ok(Meta::Floats {
            shape: vec![3],
            values: values.clone(),
            f32: false,
        }),
        _ => Err(Error::Value(format!(
            "M4Raw triplet entry {}: derived {k} is not three floats",
            e.path
        ))),
    }
}

/// Slice `slice` of one series' `kspace`, held as complex `(coils, H, W)`.
pub(super) fn held_slice(
    path: &str,
    slice: Option<i64>,
    plan: &PrecisionPlan,
) -> Result<Array<'static>> {
    let a = read(path, slice, "kspace")?.ok_or_else(|| Error::Key(format!("{path}: 'kspace'")))?;
    let a = held_kspace(a, plan)?;
    if a.ndim() != 3 {
        return Err(Error::Value(format!(
            "{path}: a k-space slice of shape {:?} is not (coils, H, W)",
            a.shape()
        )));
    }
    Ok(a)
}

/// A held `(coils, H, W)` slice as the private k-space image `(coils, H, W, 1)` a head combines.
pub(super) fn private_kspace(a: Array<'static>) -> Result<Slot<'static>> {
    let mut shape = a.shape().to_vec();
    shape.push(1);
    let image = Image::new(a.reshaped(&shape)?, None, Kind::Scalar, Domain::KSpace)?;
    Ok(Slot::Image(image))
}

fn build(i: usize, e: &Entry, held: Vec<Array<'static>>, o: &Triplet, key: &Key) -> Result<Item> {
    let (sigma, nex) = (floats(e, "sigma_root")?, floats(e, "nex_root")?);
    let sh = held[0].shape().to_vec();
    if let Some(a) = held.iter().find(|a| a.shape()[1..] != sh[1..]) {
        return Err(Error::Value(format!(
            "M4Raw triplet entry {}: series of in-plane shapes {:?} and {:?}",
            e.path,
            &sh[1..],
            &a.shape()[1..]
        )));
    }
    let mut slots = Vec::with_capacity(8);
    for (name, a) in CONTRASTS.iter().zip(held) {
        slots.push(((*name).to_owned(), private_kspace(a)?));
    }
    slots.push((SIGMA_ROOT.to_owned(), Slot::Meta(sigma)));
    slots.push((NEX_ROOT.to_owned(), Slot::Meta(nex)));
    let mut order = vec!["input".to_owned(), "target".to_owned()];
    stamp(&mut slots, &mut order, &e.meta);
    let pair = match &o.views {
        Views::None => None,
        Views::Fixed(ids) => Some(((i % 3, (i % 3 + 1) % 3), ids)),
        Views::Drawn(ids) => Some((drawn_pair(key, i, OP_VIEWS, 3)?, ids)),
    };
    if let Some(((a, b), ids)) = pair {
        let added = [
            ("contrast_idx_a".to_owned(), Slot::Meta(Meta::Int(ids[a]))),
            ("contrast_idx_b".to_owned(), Slot::Meta(Meta::Int(ids[b]))),
        ];
        insert_before(&mut slots, &mut order, "subject_index", added);
        // The views head adds `view_a` and `view_b`; their places are held here.
        let at = order.iter().position(|k| k == "contrast_idx_a");
        let at = at.unwrap_or(order.len());
        order.splice(at..at, ["view_a".to_owned(), "view_b".to_owned()]);
        let ints = Meta::List(vec![Meta::Int(a as i64), Meta::Int(b as i64)]);
        slots.push((VIEW_PAIR.to_owned(), Slot::Meta(ints)));
    }
    Ok(Item {
        subject: Subject::new(slots)?,
        links: Vec::new(),
        order,
        plain: vec!["slice_index".into()],
        notes: Vec::new(),
    })
}

/// `M4RawTripletDataset`: its views and the precision plan.
pub struct Triplet {
    views: Views,
    plan: PrecisionPlan,
}

impl Triplet {
    pub(super) fn parse(o: &Options<'_>) -> Result<Self> {
        let plan = o.precision()?;
        let views = match o.text("views")? {
            "none" => Views::None,
            mode => {
                let ids = o.ints("contrast_ids")?;
                let ids: [i64; 3] = ids.try_into().map_err(|v: Vec<i64>| {
                    Error::Value(format!("M4Raw triplet contrast_ids {v:?}: three ids"))
                })?;
                match mode {
                    "fixed" => Views::Fixed(ids),
                    "drawn" => Views::Drawn(ids),
                    m => {
                        return Err(Error::Value(format!(
                            "M4Raw triplet views={m:?}: 'none', 'fixed' or 'drawn'"
                        )));
                    }
                }
            }
        };
        Ok(Triplet { views, plan })
    }

    pub(super) fn draws(&self) -> bool {
        matches!(self.views, Views::Drawn(_))
    }

    pub(super) fn item(&self, i: usize, e: &Entry, key: &Key) -> Result<Item> {
        let paths: Vec<&str> = e
            .links
            .iter()
            .filter(|(r, _)| r == "series")
            .map(|(_, p)| p.as_str())
            .collect();
        if paths.len() != 3 {
            return Err(Error::Value(format!(
                "M4Raw triplet entry {}: {} series linked, not 3",
                e.path,
                paths.len()
            )));
        }
        let held = paths
            .iter()
            .map(|p| held_slice(p, e.slice, &self.plan))
            .collect::<Result<Vec<_>>>()?;
        build(i, e, held, self, key)
    }
}
