//! The item of `M4RawRepetitionDataset` on its single-contrast route (`_load_item`, the
//! `single_contrast` branch): one entry is one repetition group, or one slice of it; its `rep`
//! links are the group's files in manifest order.
//!
//! The family reads and decides; the heads compute (`specs_m4raw_heads`). The group is served as
//! the private group `SINGLE` (`serve`), read straight into its stack: the input repetition
//! 0, or under `input_repetition: random` the one `draw` draws (served first, the others in
//! load order, the drawn `rep_pair` target's position stamped). `same_repetition` with no stack or
//! extras reads nothing but the drawn link (`read_drawn`); its draw is over the group's links, and
//! is made again over the loaded ones when the drawn link fails. `repetition_index` and
//! `source_path` are then the drawn file's (one value per link in the entry). `RepetitionTarget`
//! serves `input`, the `target` or the n2n stack `kspace_reps`, and the extras (`input_alt`,
//! `heldout_*`, `target_alt`) under their public names.
//!
//! The family keeps the owner's reads, skips and refusals in the owner's order: a group whose files
//! all failed, the partial-load note (for `same_repetition`, only when the damage was met: an
//! unreadable header, or the drawn link's data), `serve`'s (the coil maps right before the decision),
//! then the extras' count rules (`target_alt` needs every repetition loaded, the held-out pair
//! two), and `phase_encode_axis` under `rss` without a coil axis. It serves the presence flags
//! (`heldout_b_present`, `target_alt_present`: three or more loaded), the coil maps, the entry's
//! stamps, the published `noise_covariance`, `nex_shift_source` (when shifts
//! reach a served value, so never for `same_repetition` alone), and `_pair_combine` (`rss` on a
//! coil volume: the coil head `phase_reference_rss` combines and lays out, and with
//! `phase_encode_axis` adds `acquired_pe_support`). It reserves every head key's place in the
//! owner's order. Split targets (`r2r`, `nullspace_r2r`): the Noise2Noise strategy splits the
//! input, so the measured input is served unsplit and the stack holds it alone.
//!
//! A skipped group raises the owner's validation-split `RuntimeError` text. Equivalence: bitwise
//! the family's item before M8d-3. Peak memory: the group's stack plus the served tensors.

use super::super::super::core::error::{Error, Result};
use super::super::super::kernels::math::Real;
use super::super::super::sample::array::PlaneElem;
use super::super::super::sample::precision::PrecisionPlan;
use super::super::super::sample::repetition::Known;
use super::super::super::sample::{Entry as Slot, Meta, Subject};
use super::super::family::Key;
use super::super::index::Entry;
use super::super::item::{Item, Link};
use super::super::options::Options as Opts;
use super::super::specs_m4raw::{PAIR_COMBINE, SINGLE};
use super::super::steps::{by_complex, insert_before, stamp};
use super::super::trace::Trace;
use super::cross::Layout;
use super::draw::{InputDraw, draw, position};
use super::options::{Decision, Options, extras_counts};
use super::read::{Read, read_drawn, read_side};
use super::serve::{Drawn, Side, partial_load, serve};
use num_complex::Complex;
use std::sync::OnceLock;

/// The owner's `_SkipSampleError`: this item's group cannot be read.
pub(super) fn skip(why: String) -> Error {
    Error::Skip(why)
}

/// The entry's stamps, a per-link one (a list under a random input) as the served link's value.
fn stamps(e: &Entry, o: &Options, link: usize) -> Result<Vec<(String, Meta)>> {
    if o.draw == InputDraw::First {
        return Ok(e.meta.clone());
    }
    e.meta
        .iter()
        .map(|(k, v)| match (k.as_str(), v) {
            ("repetition_index" | "source_path", Meta::List(per)) => per
                .get(link)
                .map(|m| (k.clone(), m.clone()))
                .ok_or_else(|| Error::Value(format!("[M4Raw] {k}: no value for link {link}"))),
            ("repetition_index" | "source_path", _) => Err(Error::Value(format!(
                "[M4Raw] {k} must hold one value per link under input_repetition='random'"
            ))),
            _ => Ok((k.clone(), v.clone())),
        })
        .collect()
}

/// The owner's load messages carry the slice; its repetition context does not.
fn with_slice(context: &str, e: &Entry) -> String {
    match e.slice {
        Some(s) => format!("{context} slice={s}"),
        None => context.to_owned(),
    }
}

fn build<T>(
    (idx, e): (usize, &Entry),
    m: &M4Raw,
    (read, alone): (Read, bool),
    context: String,
    key: &Key,
    trace: Option<&mut Trace>,
) -> Result<Item>
where
    T: Real + PlaneElem,
    Complex<T>: PlaneElem,
{
    let o = &m.options;
    let mut notes = partial_load(&with_slice(&context, e), &read.0);
    let positions = read.0.positions.clone();
    let (mut slots, mut link, mut maps, mut kj) = (Vec::new(), 0, Vec::new(), (0, None));
    let (one, n_links) = (o.serves_one_drawn(), read.0.n_links);
    let drawn = |n: usize| -> Result<Drawn> {
        if alone {
            link = positions[0];
            return Ok((vec![0], 1));
        }
        let (mut k, j) = draw(o.draw, o.target, key, idx, n)?;
        if one && n < n_links {
            // `read_drawn`'s draw, so an item is the same whichever route read its group.
            let d = draw(o.draw, o.target, key, idx, n_links)?.0;
            k = positions.iter().position(|&p| p == d).unwrap_or(k);
        }
        (link, kj) = (positions[k], (k, j));
        let order = std::iter::once(k).chain((0..n).filter(|&i| i != k));
        Ok((order.collect(), j.map_or(1, |j| position(j, k))))
    };
    let before = |shape: &[usize]| -> Result<()> {
        maps = super::super::coil_maps::m4raw(e, o.coil_maps, shape)?.1;
        Ok(())
    };
    let side = Side {
        role: "rep",
        p: SINGLE,
        context: context.clone(),
    };
    let sv = serve::<T>(e, m, (read, side), drawn, before, (&mut slots, &mut notes))?;
    extras_counts(o, (sv.n, sv.n_paths), &context)?;
    if o.rss && o.pe_last.is_some() && !sv.coil_axis {
        // The owner drops `acquired_pe_support` here without notice (rule 3: raise instead).
        return Err(Error::Value(format!(
            "[M4Raw] {context}: phase_encode_axis under coil_processing_mode='rss' serves \
             acquired_pe_support from coil-resolved k-space only, and this k-space has no coil axis"
        )));
    }
    let combine = o.rss && sv.coil_axis;
    slots.push((PAIR_COMBINE.into(), Slot::Meta(Meta::Bool(combine))));
    let mut order: Vec<String> = vec!["input".into(), "measured_kspace".into()];
    let mut links = vec![Link::shared("measured_kspace", "input")];
    if sv.decision == Decision::Stack {
        order.push("kspace_reps".into());
    } else {
        order.extend(["target".to_owned(), "kspace".to_owned()]);
        links.push(Link::shared("kspace", "target"));
    }
    let three = sv.n >= 3;
    let flags = [
        (o.alt, "input_alt", None),
        (o.heldout, "heldout_a", None),
        (o.heldout, "heldout_b", Some("heldout_b_present")),
        (o.target_alt, "target_alt", Some("target_alt_present")),
    ];
    for (_, name, flag) in flags.iter().filter(|f| f.0) {
        order.push((*name).into());
        if let Some(f) = flag {
            order.push((*f).into());
            slots.push(((*f).into(), Slot::Meta(Meta::Bool(three))));
        }
    }
    let source = match (sv.n >= 2 && !one, o.estimate, o.registration) {
        (true, true, _) => Some("computed"),
        (true, false, true) => Some("store"),
        _ => None,
    };
    if let Some(t) = trace {
        let at = (positions.as_slice(), kj.0, kj.1);
        super::snapshot::take(t, (e, o), (&slots, &maps), at, source)?;
    }
    for (name, slot) in maps {
        order.push(name.clone());
        slots.push((name, slot));
    }
    stamp(&mut slots, &mut order, &stamps(e, o, link)?);
    super::stores::covariance(&mut slots)?;
    if o.pe_last.is_some() && combine {
        // The coil head adds the label (`coil_head_phase_ref::SUPPORT`); its place is held here.
        let at = order.iter().position(|k| k == "slice_index");
        order.insert(at.unwrap_or(order.len()), "acquired_pe_support".into());
    }
    if let Some(source) = source {
        let added = [(
            "nex_shift_source".into(),
            Slot::Meta(Meta::Str(source.into())),
        )];
        insert_before(&mut slots, &mut order, "slice_index", added);
    }
    Ok(Item {
        subject: Subject::new(slots)?,
        links,
        order,
        plain: vec!["kspace_normalized".into()],
        notes,
    })
}

/// Item `idx` of entry `e`, with its snapshot records into `trace` (none on the cross route).
fn item(idx: usize, e: &Entry, m: &M4Raw, key: &Key, trace: Option<&mut Trace>) -> Result<Item> {
    if let Some(layout) = m.cross {
        return super::cross::item(idx, e, m, layout);
    }
    let read = match (m.options.serves_one_drawn() && trace.is_none())
        .then(|| {
            let (o, plan) = (&m.options, &m.plan);
            read_drawn(e, "rep", plan, |n| {
                Ok(draw(o.draw, o.target, key, idx, n)?.0)
            })
        })
        .transpose()?
        .flatten()
    {
        Some(read) => (read, true),
        None => (read_side(e, "rep", &m.plan)?, false),
    };
    let contrast = match e.meta.iter().find(|(k, _)| k == "contrast") {
        Some((_, Meta::Str(c))) => c.as_str(),
        _ => "UNKNOWN",
    };
    let context = format!("idx={idx} contrast={contrast}");
    let l = &read.0.0;
    if l.arrays.is_empty() {
        return Err(skip(format!(
            "[M4Raw] {}: all {} repetition files failed to load. Failures: {}",
            with_slice(&context, e),
            l.n_links,
            l.failures.join("; ")
        )));
    }
    by_complex!(l.arrays[0].dtype, "M4Raw k-space held as", |T| build::<T>(
        (idx, e),
        m,
        read,
        context,
        key,
        trace
    ))
}

/// `M4RawRepetitionDataset`: its target and extras options, precision plan and route. The owner's
/// record pass reads the header shapes; `derive` adds each linked file's `kspace` storage layout
/// for the read plan.
pub struct M4Raw {
    pub(super) options: Options,
    pub(super) plan: PrecisionPlan,
    /// The cross-contrast route (`single_contrast=False`): the layout of the pair.
    cross: Option<Layout>,
    pub(super) substitute: bool,
    /// `vendor_ids`: each entry carries the last stamp `vendor_id`.
    vendor: bool,
    /// Once bound (`M4RawGroup::bind_known`), read access to the shifts the registering head keeps:
    /// a slice entry whose files it holds is served no window read.
    pub(super) known: OnceLock<Known>,
}

impl M4Raw {
    pub(super) fn parse(o: &Opts<'_>) -> Result<Self> {
        let plan = o.precision()?;
        let options = Options::parse(o)?;
        if options.target.is_split() && !options.stack {
            return Err(Error::Value(format!(
                "M4Raw target_mode={:?}: the split targets are split by the Noise2Noise strategy \
                 from the measured input, and need n2n_pairing 'ordered' (the repetition stack)",
                options.target
            )));
        }
        // The stack holds the measured input alone, so these would align onto y itself.
        let extras = [
            (options.alt, "emit_alternate_input"),
            (options.heldout, "emit_heldout_repetitions"),
            (options.target_alt, "emit_target_alt"),
        ];
        if let Some((_, name)) = extras
            .iter()
            .find(|(on, _)| options.target.is_split() && *on)
        {
            return Err(Error::Value(format!(
                "M4Raw target_mode={:?} refuses {name}: the split serves one repetition, so it \
                 has no other repetition to publish",
                options.target
            )));
        }
        Ok(M4Raw {
            cross: Layout::parse(o, &options)?,
            options,
            plan,
            substitute: o.given("substitute_unreadable_groups")
                && o.flag("substitute_unreadable_groups")?,
            vendor: super::vendor::parse(o)?,
            known: OnceLock::new(),
        })
    }

    pub(super) fn derive(&self, entries: &mut [Entry]) -> Result<()> {
        super::vendor::check(entries, self.vendor)?;
        let roles = ["rep", "source", "target"];
        super::super::read_layout::derive_layouts(entries, &roles, "kspace")
    }

    pub(super) fn draws(&self) -> bool {
        self.options.draw != InputDraw::First
    }

    /// The file whose repetition item `i` serves alone (`read_drawn`); `None` when it reads more,
    /// or when no draw is possible.
    pub(super) fn served_alone<'e>(&self, i: usize, e: &'e Entry, key: &Key) -> Option<&'e str> {
        let o = &self.options;
        if self.cross.is_some() || !o.serves_one_drawn() {
            return None;
        }
        let k = draw(o.draw, o.target, key, i, e.links.len()).ok()?.0;
        e.links.get(k).map(|(_, p)| p.as_str())
    }

    pub(super) fn item(&self, i: usize, e: &Entry, key: &Key) -> Result<Item> {
        item(i, e, self, key, None).map(super::vendor::last)
    }

    /// `item` with the owner's loader snapshot records (`snapshot`).
    pub(super) fn item_traced(&self, i: usize, e: &Entry, key: &Key) -> Result<(Item, Trace)> {
        let mut t = Trace::default();
        let it = item(i, e, self, key, Some(&mut t)).map(super::vendor::last)?;
        Ok((it, t))
    }
}
