//! The cross-contrast route of `M4RawRepetitionDataset` (`single_contrast=False`, `_load_item`
//! after its single-contrast branch): one entry is one federated pair (`_build_federated_pairs`,
//! made by the owner's constructor in the shell), or one slice of it; it links the source
//! contrast's repetitions as `source` and the target contrast's as `target`.
//!
//! - Each side (`process_reps`), source first: read as the single-contrast route reads a group,
//!   input repetition 0, the NEX target of `m4raw_target`, registration through `m4raw::group`
//!   (the shifts memo keyed on that side's loaded files), `rss` per served tensor. The side's
//!   context is `idx=<i> <side>=<repetition group>`, without the slice.
//! - Layout: `stacked` puts the source's coil channels before the target's in `input` and
//!   `target` (`torch.cat` on the coil axis) and stamps `federated_target_channel_start` (1 under
//!   `stacked_combine: per_contrast`, else half the channels); `separate` and `target_only` serve
//!   the target side, `separate` the source's input as `kspace_source`. The source is processed
//!   under every layout, so its skips and refusals are the owner's.
//! - Keys: `input`, `target`, `kspace` (the target's tensor), `measured_kspace` (the input's),
//!   `kspace_source`, then the entry's stamps, the channel start before `slice_index`.
//!
//! Equivalence: as the single-contrast route (bitwise without a phase rotation or `rss`, allclose
//! with them). Peak memory: one side's repetitions at a time, plus both sides' served tensors.

use super::super::core::dtype::DType;
use super::super::core::error::{Error, Result};
use super::super::kernels::fft::FftReal;
use super::super::kernels::math::Real;
use super::super::kernels::math::reduce::Magnitude;
use super::super::sample::array::PlaneElem;
use super::super::sample::{Array, Domain, Entry as Slot, Image, Kind, Meta, Subject};
use super::coil::as_float;
use super::family::Key;
use super::index::Entry;
use super::item::{Item, Link};
use super::m4raw::{M4Raw, group, held, partial_load, reps_stacked, skip};
use super::m4raw_draw::InputDraw;
use super::m4raw_target::{Options as Target, Served, target};
use super::options::Options as Opts;
use super::steps::{Linked, Missing, read, read_links, stamp};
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

/// One side served: its input and target as `(2C, H, W, S)` reals, and their `(S, C, H, W)`.
type Side<T> = (Vec<T>, Vec<T>, [usize; 4]);

/// The entry's derived repetition group of `role` (`repetition_group_key` of its first file).
fn group_name<'e>(e: &'e Entry, role: &str) -> Result<&'e str> {
    let name = format!("group_{role}");
    match e.derived.iter().find(|(k, _)| *k == name) {
        Some((_, Meta::Str(s))) => Ok(s),
        _ => Err(Error::Value(format!("{}: no derived {name}", e.path))),
    }
}

fn links(idx: usize, e: &Entry, m: &M4Raw, role: &str) -> Result<(Linked, String)> {
    let plan = &m.plan;
    let get = |p: &str| {
        read(p, e.slice, "kspace").and_then(|a| a.map(|a| held(a, e.slice, plan)).transpose())
    };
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

fn side<T>(
    idx: usize,
    e: &Entry,
    m: &M4Raw,
    (l, role, context): (Linked, &str, String),
    key: &Key,
    notes: &mut Vec<String>,
) -> Result<Side<T>>
where
    T: FftReal + Real + PlaneElem,
    Complex<T>: Magnitude<R = T> + PlaneElem,
{
    notes.extend(partial_load(&context, &l));
    let (reps, _, _) = group::<T>(idx, e, m, (l, role), context, key)?;
    let (tgt, declined) = target(&reps, &m.options)?;
    if let Some(n) = declined {
        notes.push(format!("loo_declined:{n}"));
    }
    let s4 = reps.shape4();
    let rss = m.options.rss && reps.coils.is_some();
    let served = |z: &[Complex<T>]| -> Result<Vec<T>> {
        if rss {
            let k = super::super::coils::kspace::phase_reference_rss(z, s4, 1)?;
            reps_stacked(&k, [s4[0], 1, s4[2], s4[3]])
        } else {
            reps_stacked(z, s4)
        }
    };
    let input = served(reps.input())?;
    let target = match tgt {
        Some(Served::Input) => input.clone(),
        Some(Served::Own(t)) => served(t.as_slice())?,
        None => {
            return Err(Error::Value(
                "[M4Raw] a cross-contrast side has no target".into(),
            ));
        }
    };
    let c = if rss { 1 } else { s4[1] };
    Ok((input, target, [s4[0], c, s4[2], s4[3]]))
}

fn pair<T>(
    idx: usize,
    e: &Entry,
    m: &M4Raw,
    (layout, key): (Layout, &Key),
    first: (Linked, String),
) -> Result<Item>
where
    T: FftReal + Real + PlaneElem,
    Complex<T>: Magnitude<R = T> + PlaneElem,
{
    let mut notes = Vec::new();
    let (l, context) = first;
    let dtype = l.arrays[0].dtype();
    let source = side::<T>(idx, e, m, (l, "source", context), key, &mut notes)?;
    let (l, context) = links(idx, e, m, "target")?;
    if l.arrays[0].dtype() != dtype {
        return Err(Error::Type(
            "[M4Raw] the source and target k-space are held in different dtypes".into(),
        ));
    }
    let tgt = side::<T>(idx, e, m, (l, "target", context), key, &mut notes)?;
    let image = |v: Vec<T>, [s, c, h, w]: [usize; 4]| -> Result<Slot<'static>> {
        let a = as_float(Array::owned(&[2 * c, h, w, s], v)?, &m.plan)?;
        Ok(Slot::Image(Image::new(
            a,
            None,
            Kind::Scalar,
            Domain::Image,
        )?))
    };
    let (ss, ts) = (source.2, tgt.2);
    let mut slots: Vec<(String, Slot<'static>)> = Vec::new();
    let mut start = None;
    match layout {
        Layout::Stacked { per_contrast } => {
            if (ss[0], ss[2], ss[3]) != (ts[0], ts[2], ts[3]) {
                return Err(Error::Runtime(format!(
                    "Sizes of tensors must match except in dimension 1: the source k-space is \
                     {ss:?} and the target {ts:?} (S, C, H, W)"
                )));
            }
            let shape = [ss[0], ss[1] + ts[1], ss[2], ss[3]];
            let (mut input, mut target) = (source.0, source.1);
            input.extend(tgt.0);
            target.extend(tgt.1);
            slots.push(("input".into(), image(input, shape)?));
            slots.push(("target".into(), image(target, shape)?));
            start = Some(if per_contrast { 1 } else { shape[1] as i64 });
        }
        Layout::Separate | Layout::TargetOnly => {
            slots.push(("input".into(), image(tgt.0, ts)?));
            slots.push(("target".into(), image(tgt.1, ts)?));
            if layout == Layout::Separate {
                slots.push(("kspace_source".into(), image(source.0, ss)?));
            }
        }
    }
    let mut order: Vec<String> = ["input", "target", "kspace", "measured_kspace"]
        .map(String::from)
        .to_vec();
    if layout == Layout::Separate {
        order.push("kspace_source".into());
    }
    stamp(&mut slots, &mut order, &e.meta);
    if let Some(start) = start {
        let at = order
            .iter()
            .position(|k| k == "slice_index")
            .unwrap_or(order.len());
        order.insert(at, "federated_target_channel_start".into());
        slots.push((
            "federated_target_channel_start".into(),
            Slot::Meta(Meta::Int(start)),
        ));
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
pub fn item(idx: usize, e: &Entry, m: &M4Raw, layout: &Layout, key: &Key) -> Result<Item> {
    let first = links(idx, e, m, "source")?;
    match first.0.arrays[0].dtype() {
        DType::C64 => pair::<f32>(idx, e, m, (*layout, key), first),
        DType::C128 => pair::<f64>(idx, e, m, (*layout, key), first),
        d => Err(Error::Type(format!("M4Raw k-space held as {}", d.name()))),
    }
}
