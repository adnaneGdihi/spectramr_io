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
//! Equivalence: the heads' output is the family's before M8d-3, bitwise. Peak memory: both sides'
//! stacks, and a slice entry's two windows under `estimate`.

use super::super::core::error::{Error, Result};
use super::super::kernels::math::Real;
use super::super::sample::array::PlaneElem;
use super::super::sample::repetition::{
    AS_INPUT, CONTEXT, EXCLUDE, FILES, INCLUDE, LOO, ORDER, SHIFTS, WINDOW, key,
};
use super::super::sample::{Array, Entry as Slot, Meta, Subject};
use super::index::Entry;
use super::item::{Item, Link};
use super::m4raw::{M4Raw, partial_load, read_rep, skip};
use super::m4raw_draw::InputDraw;
use super::m4raw_options::{Decision, Options as Target, decide};
use super::m4raw_stores::served_shifts;
use super::m4raw_window::{read_window, tokens};
use super::options::Options as Opts;
use super::specs_m4raw::{PAIR_COMBINE, SIDES};
use super::steps::{Linked, Missing, by_complex, image_slot, read_links, stamp};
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

/// The entry's derived repetition group of `role` (`repetition_group_key` of its first file).
fn group_name<'e>(e: &'e Entry, role: &str) -> Result<&'e str> {
    let name = format!("group_{role}");
    match e.derived(&name) {
        Some(Meta::Str(s)) => Ok(s),
        _ => Err(Error::Value(format!("{}: no derived {name}", e.path))),
    }
}

fn links(idx: usize, e: &Entry, m: &M4Raw, role: &str) -> Result<(Linked, String)> {
    let get = |p: &str| read_rep(p, e, &m.plan);
    let l = read_links(e, role, "kspace", Missing::Note, get)?;
    let context = format!("idx={idx} {role}={}", group_name(e, role)?);
    if l.arrays.is_empty() {
        return Err(skip(format!(
            "[M4Raw] {context}: all {} repetition files failed to load. Failures: {}",
            l.n_links,
            l.failures.join("; ")
        )));
    }
    Ok((l, context))
}

/// One side `role` read into `l`, served as group `p`; `(S, C, H, W)` of one repetition and
/// whether the files carry a coil axis.
fn side<T>(
    e: &Entry,
    m: &M4Raw,
    (l, role, context): (Linked, &str, String),
    p: &str,
    (slots, notes): (&mut Vec<(String, Slot<'static>)>, &mut Vec<String>),
) -> Result<([usize; 4], bool)>
where
    T: Real + PlaneElem,
    Complex<T>: PlaneElem,
{
    let o = &m.options;
    notes.extend(partial_load(&context, &l));
    let shape = l.arrays[0].shape().to_vec();
    if l.arrays.iter().any(|a| a.shape() != shape.as_slice()) || !(3..=4).contains(&shape.len()) {
        return Err(Error::Value(format!(
            "[M4Raw] {context}: repetitions of unequal or non-volume shape"
        )));
    }
    let (rank, coil_axis) = (shape.len(), shape.len() == 4);
    let c = if coil_axis { shape[1] } else { 1 };
    let s4 = [shape[0], c, shape[rank - 2], shape[rank - 1]];
    let (n, n_paths) = (l.arrays.len(), l.n_links);
    let mut stack: Vec<Complex<T>> = Vec::with_capacity(n * s4.iter().product::<usize>());
    for a in &l.arrays {
        stack.extend_from_slice(a.view::<Complex<T>>().map_err(|_| {
            Error::Type(format!(
                "[M4Raw] {context}: repetition held as {}",
                a.dtype().name()
            ))
        })?);
    }
    let mut put = |suffix: &str, v: Slot<'static>| slots.push((key(p, suffix), v));
    if o.estimate {
        if n >= 2 {
            put(FILES, Slot::Meta(tokens(e, role, &l.positions)?));
            if e.slice.is_some() {
                let win = read_window(e, role, &l.positions, [c, s4[2], s4[3]], &m.plan)?;
                put(WINDOW, image_slot(win)?);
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
    let stacked = Array::owned(&[n * s4[0], c, s4[2], s4[3]], stack)?;
    slots.push((p.to_owned(), image_slot(stacked)?));
    Ok((s4, coil_axis))
}

fn pair<T>(
    idx: usize,
    e: &Entry,
    m: &M4Raw,
    layout: Layout,
    first: (Linked, String),
) -> Result<Item>
where
    T: Real + PlaneElem,
    Complex<T>: PlaneElem,
{
    let (mut slots, mut notes) = (Vec::new(), Vec::new());
    let (l, context) = first;
    let dtype = l.arrays[0].dtype();
    let sink = (&mut slots, &mut notes);
    let (_, src_coils) = side::<T>(e, m, (l, "source", context), SIDES[0], sink)?;
    let (l, context) = links(idx, e, m, "target")?;
    if l.arrays[0].dtype() != dtype {
        return Err(Error::Type(
            "[M4Raw] the source and target k-space are held in different dtypes".into(),
        ));
    }
    let sink = (&mut slots, &mut notes);
    let (_, tgt_coils) = side::<T>(e, m, (l, "target", context), SIDES[1], sink)?;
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
pub fn item(idx: usize, e: &Entry, m: &M4Raw, layout: &Layout) -> Result<Item> {
    let first = links(idx, e, m, "source")?;
    by_complex!(
        first.0.arrays[0].dtype(),
        "M4Raw k-space held as",
        |T| pair::<T>(idx, e, m, *layout, first)
    )
}
