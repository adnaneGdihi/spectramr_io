//! The cross-contrast route of `M4RawRepetitionDataset` (`single_contrast=False`, `_load_item`
//! after its single-contrast branch): one entry is one federated pair (`_build_federated_pairs`,
//! made by the owner's constructor in the shell), or one slice of it; it links the source
//! contrast's repetitions as `source` and the target contrast's as `target`.
//!
//! The family reads; the heads compute (`specs_m4raw_heads`). Each side, source first, is served
//! as a private repetition group (`serve`, prefixes `SIDES`) in load order, the input
//! repetition 0. The family keeps the owner's skips and refusals in the owner's order: a side whose
//! files all failed, the partial-load note, `serve`'s, the dtype of the two sides, and under
//! `rss` a pair with a coil axis on one side only. A side's context is `idx=<i> <side>=<repetition
//! group>`, without the slice.
//!
//! `_pair_combine` says whether the coil head combines (`rss` on coil volumes). The family reserves
//! the heads' keys in the owner's order: `input`, `target`, `kspace` (the target's tensor),
//! `measured_kspace` (the input's), `kspace_source` under `separate`, then the entry's stamps,
//! `federated_target_channel_start` before `slice_index` under `stacked`.
//!
//! Equivalence: the heads' output is the family's before M8d-3, bitwise. Peak memory: both sides'
//! stacks, and on a miss a slice entry's two windows under `estimate`.

use super::super::super::core::error::{Error, Result};
use super::super::super::kernels::math::Real;
use super::super::super::sample::array::PlaneElem;
use super::super::super::sample::{Entry as Slot, Meta, Subject};
use super::super::index::Entry;
use super::super::item::{Item, Link};
use super::super::options::Options as Opts;
use super::super::specs_m4raw::{PAIR_COMBINE, SIDES};
use super::super::steps::{by_complex, stamp};
use super::draw::InputDraw;
use super::options::{Decision, Options as Target};
use super::repetitions::M4Raw;
use super::serve::{Side, partial_load, serve, undrawn};
use super::stack::{Read, links};
use num_complex::Complex;

/// `source_layout` (and `stacked_combine` under `stacked`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Layout {
    Stacked { per_contrast: bool },
    Separate,
    TargetOnly,
}

impl Layout {
    /// The route is taken when `source_layout` is given; what the owner refuses or never reads on
    /// it is refused here.
    pub fn parse(o: &Opts<'_>, t: &Target) -> Result<Option<Layout>> {
        let per_contrast = match o
            .given("stacked_combine")
            .then(|| o.text("stacked_combine"))
        {
            None => false,
            Some(v) => match v? {
                "per_contrast" => true,
                m => {
                    return Err(Error::Value(format!(
                        "M4Raw stacked_combine={m:?}: recorded only as 'per_contrast'"
                    )));
                }
            },
        };
        if !o.given("source_layout") {
            if per_contrast {
                return Err(Error::Value(
                    "M4Raw stacked_combine needs source_layout".into(),
                ));
            }
            return Ok(None);
        }
        let layout = match o.text("source_layout")? {
            "stacked" => Layout::Stacked { per_contrast },
            "separate" => Layout::Separate,
            "target_only" => Layout::TargetOnly,
            m => return Err(Error::Value(format!("M4Raw source_layout={m:?}"))),
        };
        let unread = [
            (
                per_contrast && !matches!(layout, Layout::Stacked { .. }),
                "stacked_combine",
            ),
            (t.target.is_split(), "a split target_mode"),
            (t.draw != InputDraw::First, "input_repetition='random'"),
            (t.stack, "repetition_stack"),
            (t.alt, "emit_alternate_input"),
            (t.heldout, "emit_heldout_repetitions"),
            (t.target_alt, "emit_target_alt"),
            (t.coil_maps, "coil_maps"),
            (t.pe_last.is_some(), "phase_encode_axis"),
        ];
        if let Some((_, name)) = unread.iter().find(|(hit, _)| *hit) {
            return Err(Error::Value(format!(
                "M4Raw {name} is not served on the cross-contrast route (source_layout={layout:?})"
            )));
        }
        Ok(Some(layout))
    }
}

/// One side `role` read into `l`, served as group `p`; whether the files carry a coil axis.
fn side<T>(
    e: &Entry,
    m: &M4Raw,
    (read, role, context): (Read, &str, String),
    p: &str,
    (slots, notes): (&mut Vec<(String, Slot<'static>)>, &mut Vec<String>),
) -> Result<bool>
where
    T: Real + PlaneElem,
    Complex<T>: PlaneElem,
{
    notes.extend(partial_load(&context, &read.0));
    let side = Side { role, p, context };
    let served = serve::<T>(e, m, (read, side), undrawn, |_| Ok(()), (slots, notes))?;
    if served.decision == Decision::Stack {
        return Err(Error::Value(
            "[M4Raw] a cross-contrast side has no target".into(),
        ));
    }
    Ok(served.coil_axis)
}

fn pair<T>(idx: usize, e: &Entry, m: &M4Raw, layout: Layout, first: (Read, String)) -> Result<Item>
where
    T: Real + PlaneElem,
    Complex<T>: PlaneElem,
{
    let (mut slots, mut notes) = (Vec::new(), Vec::new());
    let (l, context) = first;
    let dtype = l.0.arrays[0].dtype;
    let sink = (&mut slots, &mut notes);
    let src_coils = side::<T>(e, m, (l, "source", context), SIDES[0], sink)?;
    let (l, context) = links(idx, e, m, "target")?;
    if l.0.arrays[0].dtype != dtype {
        return Err(Error::Type(
            "[M4Raw] the source and target k-space are held in different dtypes".into(),
        ));
    }
    let sink = (&mut slots, &mut notes);
    let tgt_coils = side::<T>(e, m, (l, "target", context), SIDES[1], sink)?;
    let combine = m.options.rss && src_coils;
    if (m.options.rss && tgt_coils) != combine {
        return Err(Error::Value(
            "[M4Raw] coil_processing_mode='rss' combines coil volumes, and one side of this \
             pair has a coil axis and the other none"
                .into(),
        ));
    }
    slots.push((PAIR_COMBINE.into(), Slot::Meta(Meta::Bool(combine))));
    let mut order: Vec<String> = ["input", "target", "kspace", "measured_kspace"]
        .map(String::from)
        .to_vec();
    if layout == Layout::Separate {
        order.push("kspace_source".into());
    }
    stamp(&mut slots, &mut order, &e.meta);
    if matches!(layout, Layout::Stacked { .. }) {
        let at = order.iter().position(|k| k == "slice_index");
        order.insert(
            at.unwrap_or(order.len()),
            "federated_target_channel_start".into(),
        );
    }
    Ok(Item {
        subject: Subject::new(slots)?,
        links: vec![
            Link::shared("kspace", "target"),
            Link::shared("measured_kspace", "input"),
        ],
        order,
        plain: Vec::new(),
        notes,
    })
}

/// Item `idx` of the pair entry `e`.
pub fn item(idx: usize, e: &Entry, m: &M4Raw, layout: Layout) -> Result<Item> {
    let first = links(idx, e, m, "source")?;
    by_complex!(
        first.0.0.arrays[0].dtype,
        "M4Raw k-space held as",
        |T| pair::<T>(idx, e, m, layout, first)
    )
}
