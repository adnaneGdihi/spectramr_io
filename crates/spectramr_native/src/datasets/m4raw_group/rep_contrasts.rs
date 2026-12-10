//! The item of `M4RawRepetitionTripletDataset` (`m4raw_repetition_triplet.py:56`): one valid slice
//! of a registered subject, `input` one acquired repetition per contrast and `target` another. The
//! owner's constructor stays Python (the registered triplet's records and protocols, the
//! repetitions, each contrast's rigid fit, each repetition's noise power); an entry links every
//! repetition under its contrast's role (`T1`, `T2`, `FLAIR`, sorted as the owner globs them) and
//! derives the fits `(3, 3)` `(dy, dx, slice offset)` and each link's `sqrt(sigma2)`.
//!
//! - Pair per contrast: the first two repetitions (`pairs: first`, validation), or an ordered pair
//!   of distinct ones drawn uniformly (the owner's `random.sample(reps, 2)`), keyed on the draw
//!   scope's root and pass and the item, op `m4raw_rep_triplet.pair.<contrast>`: distribution-only.
//! - Per repetition (`_image`): slice `s - offset` held as complex (a negative one raises the
//!   owner's `IndexError`), served as the private k-space `specs_m4raw::REP_INPUTS[j]` or
//!   `REP_TARGETS[j]` `(C, H, W, 1)`; in that key order the six `sqrt(sigma2)` as `SIGMA_ROOT` and
//!   the six in-plane moves `(dy, dx)` (each contrast's fit) as `REP_SHIFTS` `(6, 2)`.
//! - The heads (`specs_m4raw`): `noise_power` float32 `(3,)` from the targets as acquired
//!   (`AcquiredNoisePower`), the sub-pixel moves (`RepetitionRegister`), the noise-unit RSS, and
//!   `input`, `target` `(3, H, W, 1)` as float.
//!
//! Equivalence: allclose (FFTs, SLEEF against glibc `cos`/`sin` in the ramp);
//! `noise_power` bitwise. Peak memory: the six repetitions' slices.

use super::super::super::core::error::{Error, Result};
use super::super::super::sample::precision::PrecisionPlan;
use super::super::super::sample::{Array, Entry as Slot, Meta, Subject};
use super::super::family::Key;
use super::super::index::Entry;
use super::super::item::Item;
use super::super::options::Options;
use super::super::specs_m4raw::{REP_INPUTS, REP_SHIFTS, REP_TARGETS, SIGMA_ROOT};
use super::super::steps::stamp;
use super::contrasts::{held_slice, private_kspace};
use super::draw::drawn_pair;
use std::path::Path;

pub const OP_PAIR: &str = "m4raw_rep_triplet.pair";
const ROLES: [&str; 3] = ["T1", "T2", "FLAIR"];

/// The held k-space `(C, H, W)` of repetition `path` at slice `s - offset`.
fn repetition(path: &str, s: i64, offset: i64, plan: &PrecisionPlan) -> Result<Array<'static>> {
    if s - offset < 0 {
        let name = Path::new(path)
            .file_name()
            .map_or(path.into(), |n| n.to_string_lossy());
        return Err(Error::Index(format!(
            "{name}: slice {s} with registration offset {offset} is negative"
        )));
    }
    held_slice(path, Some(s - offset), plan)
}

/// The three repetitions under `names`, refused as the owner's `torch.stack` refuses unequal
/// images (its RSS is `(H, W)`, so only the in-plane shapes must agree).
fn served(
    names: &[&str; 3],
    parts: Vec<Array<'static>>,
    slots: &mut Vec<(String, Slot<'static>)>,
) -> Result<()> {
    let plane = parts[0].shape()[1..].to_vec();
    if parts.iter().any(|p| p.shape()[1..] != plane[..]) {
        return Err(Error::Runtime(
            "stack expects each tensor to be equal size (the contrasts' matrices differ)".into(),
        ));
    }
    for (name, p) in names.iter().zip(parts) {
        slots.push(((*name).to_owned(), private_kspace(p)?));
    }
    Ok(())
}

/// `M4RawRepetitionTripletDataset`: fixed or drawn pairs, and the precision plan.
pub struct RepTriplet {
    drawn: bool,
    plan: PrecisionPlan,
}

impl RepTriplet {
    pub(super) fn parse(o: &Options<'_>) -> Result<Self> {
        let plan = o.precision()?;
        let drawn = match o.text("pairs")? {
            "first" => false,
            "drawn" => true,
            m => {
                return Err(Error::Value(format!(
                    "M4Raw repetition triplet pairs={m:?}: 'first' or 'drawn'"
                )));
            }
        };
        Ok(RepTriplet { drawn, plan })
    }

    pub(super) fn draws(&self) -> bool {
        self.drawn
    }

    pub(super) fn item(&self, i: usize, e: &Entry, key: &Key) -> Result<Item> {
        let floats = |k: &str| {
            e.derived_floats(k)
                .ok_or_else(|| Error::Value(format!("{}: no derived {k}", e.path)))
        };
        let (fshape, fits) = floats("fits")?;
        let (_, sigma) = floats("sigma_root")?;
        let s = e
            .slice
            .ok_or_else(|| Error::Value(format!("{}: no slice", e.path)))?;
        if fshape != [3usize, 3].as_slice() || sigma.len() != e.links.len() {
            return Err(Error::Value(format!(
                "{}: fits (3, 3), one sigma per link",
                e.path
            )));
        }
        let (mut xs, mut ys, mut moves) = (Vec::new(), Vec::new(), Vec::with_capacity(6));
        let (mut sx, mut sy) = (Vec::with_capacity(3), Vec::with_capacity(3));
        for (j, role) in ROLES.iter().enumerate() {
            let at: Vec<usize> = (0..e.links.len())
                .filter(|&l| e.links[l].0 == *role)
                .collect();
            if at.len() < 2 {
                return Err(Error::Value(format!(
                    "{}: fewer than two {role} repetitions",
                    e.path
                )));
            }
            let (a, b) = if self.drawn {
                drawn_pair(key, i, &format!("{OP_PAIR}.{role}"), at.len())?
            } else {
                (0, 1)
            };
            let fit = &fits[3 * j..3 * j + 3];
            let (la, lb) = (at[a], at[b]);
            let offset = fit[2] as i64;
            xs.push(repetition(&e.links[la].1, s, offset, &self.plan)?);
            ys.push(repetition(&e.links[lb].1, s, offset, &self.plan)?);
            sx.push(sigma[la]);
            sy.push(sigma[lb]);
            moves.extend_from_slice(&fit[..2]);
        }
        let mut slots = Vec::with_capacity(10);
        served(&REP_INPUTS, xs, &mut slots)?;
        served(&REP_TARGETS, ys, &mut slots)?;
        sx.extend(sy);
        let roots = Meta::Floats {
            shape: vec![6],
            values: sx,
            f32: false,
        };
        slots.push((SIGMA_ROOT.into(), Slot::Meta(roots)));
        // Input and target of one contrast take that contrast's move.
        let values = [&moves[..], &moves[..]].concat();
        let shifts = Meta::Floats {
            shape: vec![6, 2],
            values,
            f32: false,
        };
        slots.push((REP_SHIFTS.into(), Slot::Meta(shifts)));
        // `noise_power` is the heads'; its place is held here.
        let mut order = vec!["input".into(), "target".into(), "noise_power".into()];
        stamp(&mut slots, &mut order, &e.meta);
        Ok(Item {
            subject: Subject::new(slots)?,
            links: Vec::new(),
            order,
            plain: vec!["slice_index".into()],
            notes: Vec::new(),
        })
    }
}
