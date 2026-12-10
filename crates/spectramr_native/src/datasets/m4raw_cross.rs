//! The cross-contrast route of `M4RawRepetitionDataset` (`single_contrast=False`, `_load_item`
//! after its single-contrast branch): one entry is one federated pair (`_build_federated_pairs`,
//! made by the owner's constructor in the shell), or one slice of it; it links the source
//! contrast's repetitions as `source` and the target contrast's as `target`.
//!
//! The family reads; the heads compute (`specs_m4raw_heads`). Each side, source first, is served
//! as a private repetition group (`sample::repetition`, prefixes `SIDES`) in load order, the input
//! repetition 0: the stack, its order, its context, the target decision (`m4raw_options::decide`)
//! and what registration reads (the shift store's `nex_shifts_<side>`, or under `nex_shifts:
//! estimate` the file tokens and, on a slice entry, the window). The family keeps the owner's skips
//! and refusals in the owner's order: a side whose files all failed, the partial-load note, the
//! store's partial-load refusal or the window reads, the count rules, the leave-one-out note, the
//! dtype of the two sides, and under `rss` a pair with a coil axis on one side only. A side's
//! context is `idx=<i> <side>=<repetition group>`, without the slice.
//!
//! `_pair_combine` says whether the coil head combines (`rss` on coil volumes). The family reserves
//! the heads' keys in the owner's order: `input`, `target`, `kspace` (the target's tensor),
//! `measured_kspace` (the input's), `kspace_source` under `separate`, then the entry's stamps,
//! `federated_target_channel_start` before `slice_index` under `stacked`.
//!
//! Under `estimate` a slice entry's window is read only when the registering head does not hold
//! the shifts of its files (`Cross`, read-only), as the family memo did before M8d-3; on a hit
//! `p_window` is served as None.
//!
//! Equivalence: the heads' output is the family's before M8d-3, bitwise. Peak memory: both sides'
//! stacks, and on a miss a slice entry's two windows under `estimate`.

use super::super::core::error::{Error, Result};
use super::super::kernels::math::Real;
use super::super::sample::array::PlaneElem;
use super::super::sample::repetition::{
    AS_INPUT, CONTEXT, EXCLUDE, FILES, INCLUDE, Known, LOO, ORDER, SHIFTS, WINDOW, key,
};
use super::super::sample::{Entry as Slot, Meta, Subject};
use super::index::Entry;
use super::item::{Item, Link};
use super::m4raw::{M4Raw, partial_load};
use super::m4raw_draw::InputDraw;
use super::m4raw_options::{Decision, Options as Target, decide};
use super::m4raw_stack::{Read, links};
use super::m4raw_stores::served_shifts;
use super::m4raw_window::{known_files, read_window, tokens};
use super::options::Options as Opts;
use super::specs_m4raw::{PAIR_COMBINE, SIDES};
use super::steps::{by_complex, image_slot, stamp};
use num_complex::Complex;
use std::sync::OnceLock;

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

/// The route's layout, and once bound (`Family::bind_known`) read access to the shifts the
/// registering head keeps: a slice entry whose files it holds is served no window read.
pub struct Cross {
    layout: Layout,
    known: OnceLock<Known>,
}

impl Cross {
    pub fn parse(o: &Opts<'_>, t: &Target) -> Result<Option<Cross>> {
        let known = OnceLock::new();
        Ok(Layout::parse(o, t)?.map(|layout| Cross { layout, known }))
    }
}

/// Binds the head's hint to the route, when it is taken.
pub fn bind(c: &Option<Cross>, k: Known) {
    if let Some(c) = c {
        let _ = c.known.set(k);
    }
}

/// One side `role` read into `l`, served as group `p`; `(S, C, H, W)` of one repetition and
/// whether the files carry a coil axis.
fn side<T>(
    e: &Entry,
    m: &M4Raw,
    ((l, parts), role, context): (Read, &str, String),
    (p, known): (&str, Option<&Known>),
    (slots, notes): (&mut Vec<(String, Slot<'static>)>, &mut Vec<String>),
) -> Result<([usize; 4], bool)>
where
    T: Real + PlaneElem,
    Complex<T>: PlaneElem,
{
    let o = &m.options;
    notes.extend(partial_load(&context, &l));
    let shape = l.arrays[0].shape.clone();
    if l.arrays.iter().any(|a| a.shape != shape) || !(3..=4).contains(&shape.len()) {
        return Err(Error::Value(format!(
            "[M4Raw] {context}: repetitions of unequal or non-volume shape"
        )));
    }
    let (rank, coil_axis) = (shape.len(), shape.len() == 4);
    let c = if coil_axis { shape[1] } else { 1 };
    let s4 = [shape[0], c, shape[rank - 2], shape[rank - 1]];
    let (n, n_paths) = (l.arrays.len(), l.n_links);
    let dt = <Complex<T> as PlaneElem>::DTYPE;
    if let Some(a) = l.arrays.iter().find(|a| a.dtype != dt) {
        let held = a.dtype.name();
        return Err(Error::Type(format!(
            "[M4Raw] {context}: repetition held as {held}"
        )));
    }
    let stack = parts.stack(n, &shape, dt)?;
    let mut put = |suffix: &str, v: Slot<'static>| slots.push((key(p, suffix), v));
    if o.estimate {
        if n >= 2 {
            let t = tokens(e, role, &l.positions)?;
            let window = match e.slice {
                None => None,
                Some(_) if known_files(known, &t) => Some(Slot::Meta(Meta::None)),
                Some(_) => {
                    let win = read_window(e, role, &l.positions, [c, s4[2], s4[3]], &m.plan)?;
                    Some(image_slot(win)?)
                }
            };
            put(FILES, Slot::Meta(t));
            if let Some(w) = window {
                put(WINDOW, w);
            }
        }
    } else if let Some(all) = served_shifts(e, role, o.registration, (n, n_paths), &context)? {
        let values = all.iter().flat_map(|&(y, x)| [y, x]).collect();
        put(
            SHIFTS,
            Slot::Meta(Meta::Floats {
                shape: vec![n, 2],
                values,
                f32: false,
            }),
        );
    }
    let first = l.positions.first() == Some(&0);
    let (d, declined) = decide(n, first, n_paths, &context, o)?;
    if let Some(n) = declined {
        notes.push(format!("loo_declined:{n}"));
    }
    let loo = match d {
        Decision::Input => AS_INPUT,
        Decision::Value { exclude: true } => EXCLUDE,
        Decision::Value { exclude: false } => INCLUDE,
        Decision::Stack => {
            return Err(Error::Value(
                "[M4Raw] a cross-contrast side has no target".into(),
            ));
        }
    };
    put(LOO, Slot::Meta(Meta::Str(loo.into())));
    put(
        ORDER,
        Slot::Meta(Meta::List((0..n as i64).map(Meta::Int).collect())),
    );
    put(CONTEXT, Slot::Meta(Meta::Str(context)));
    let stacked = stack.reshaped(&[n * s4[0], c, s4[2], s4[3]])?;
    slots.push((p.to_owned(), image_slot(stacked)?));
    Ok((s4, coil_axis))
}

fn pair<T>(idx: usize, e: &Entry, m: &M4Raw, cross: &Cross, first: (Read, String)) -> Result<Item>
where
    T: Real + PlaneElem,
    Complex<T>: PlaneElem,
{
    let (layout, known) = (cross.layout, cross.known.get());
    let (mut slots, mut notes) = (Vec::new(), Vec::new());
    let (l, context) = first;
    let dtype = l.0.arrays[0].dtype;
    let sink = (&mut slots, &mut notes);
    let (_, src_coils) = side::<T>(e, m, (l, "source", context), (SIDES[0], known), sink)?;
    let (l, context) = links(idx, e, m, "target")?;
    if l.0.arrays[0].dtype != dtype {
        return Err(Error::Type(
            "[M4Raw] the source and target k-space are held in different dtypes".into(),
        ));
    }
    let sink = (&mut slots, &mut notes);
    let (_, tgt_coils) = side::<T>(e, m, (l, "target", context), (SIDES[1], known), sink)?;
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
pub fn item(idx: usize, e: &Entry, m: &M4Raw, cross: &Cross) -> Result<Item> {
    let first = links(idx, e, m, "source")?;
    by_complex!(
        first.0.0.arrays[0].dtype,
        "M4Raw k-space held as",
        |T| pair::<T>(idx, e, m, cross, first)
    )
}
