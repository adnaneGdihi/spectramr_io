//! The item of `M4RawRepetitionDataset` on its single-contrast route (`_load_item`, the
//! `single_contrast` branch): one entry is one repetition group, or one slice of it; its `rep`
//! links are the group's files in manifest order.
//!
//! - Read: each repetition's `kspace` (the entry's slice only) through `kspace_h5::read`, held as
//!   complex (`held_kspace`), `(S, C, H, W)`. A missing or unreadable file is dropped and noted
//!   (the owner's warning); an out-of-range slice raises `IndexError`; none loaded skips.
//! - Input: repetition 0, or under `input_repetition: random` the one `m4raw_draw` draws, moved
//!   to the front with the others in order (`_nex_target`'s reorder); `repetition_index` and
//!   `source_path` are then the drawn file's (one value per link in the entry).
//! - Target (`_nex_target`): `m4raw_target`. Extra repetitions (`input_alt`, `heldout_*`,
//!   `target_alt`, the n2n stack) are `kernels::repetition::phase_align` onto the input.
//! - Split targets (`r2r`, `nullspace_r2r`): `m4raw_split` replaces the input by its first half;
//!   the second is the target, or the n2n stack's one slot; `input_measured` is the acquired
//!   repetition when the chain reads it. The cross-contrast route is `m4raw_cross`, built from
//!   the same `group`.
//! - `rss`: `coils::kspace::phase_reference_rss` on every served tensor of a coil volume; with
//!   `phase_encode_axis`, the input's acquired lines per slice before the combine as the uint8
//!   `acquired_pe_support` label `(1, H, W, S)` (`project::acquired`'s `lines`).
//! - Layout `_to_torchio_stacked`: `(S, C, H, W)` -> `(2C, H, W, S)` `[Re c0, Im c0, ..]`, as float.
//!
//! A skipped group raises the owner's validation-split `RuntimeError` text. Equivalence: bitwise
//! without a phase rotation or `rss`; allclose with them. Peak memory: the group's repetitions
//! plus the served tensors.

use super::super::core::dtype::{as_bytes, cast};
use super::super::core::error::{Error, Result};
use super::super::kernels::fft::FftReal;
use super::super::kernels::math::Real;
use super::super::kernels::math::elem::Elem;
use super::super::kernels::math::permute::permute_threads;
use super::super::kernels::repetition::register::{group_shifts, window};
use super::super::sample::array::PlaneElem;
use super::super::sample::precision::PrecisionPlan;
use super::super::sample::{Array, Domain, Entry as Slot, Image, Kind, Meta, Subject};
use super::super::transforms::project::acquired;
use super::family::{Family, Key};
use super::held::held_kspace;
use super::index::{Entry, Index};
use super::item::{Item, Link};
use super::kspace_h5::kspace_shape;
use super::m4raw_draw::{InputDraw, draw};
use super::m4raw_target::{Options, Reps, Served, extras, target};
use super::options::Options as Opts;
use super::steps::{
    Linked, Missing, by_complex, float_image, insert_before, read, read_links, stamp,
};
use num_complex::Complex;

/// The owner's `_SkipSampleError`: this item's group cannot be read.
pub(super) fn skip(why: String) -> Error {
    Error::Skip(why)
}

/// A read repetition held as complex, a slice read given its leading slice axis back.
pub(super) fn held(
    a: Array<'static>,
    slice: Option<i64>,
    plan: &PrecisionPlan,
) -> Result<Array<'static>> {
    let a = held_kspace(a, plan)?;
    if slice.is_none() {
        return Ok(a);
    }
    let mut s = vec![1];
    s.extend_from_slice(a.shape());
    a.reshaped(&s)
}

/// Repetition `path` of `e`: its `kspace` (the entry's slice) read and held as complex.
pub(super) fn read_rep(
    path: &str,
    e: &Entry,
    plan: &PrecisionPlan,
) -> Result<Option<Array<'static>>> {
    read(path, e.slice, "kspace").and_then(|a| a.map(|a| held(a, e.slice, plan)).transpose())
}

/// `z` `(S, C, H, W)` served as `(2C, H, W, S)` reals, after the phase-referenced coil RSS (one
/// coil) when `rss`; with the shape served.
pub(super) fn served<T>(z: &[Complex<T>], s4: [usize; 4], rss: bool) -> Result<(Vec<T>, [usize; 4])>
where
    T: FftReal + Real + PlaneElem,
    Complex<T>: Elem<R = T> + PlaneElem,
{
    if rss {
        let k = super::super::coils::kspace::phase_reference_rss(z, s4, 1)?;
        let s = [s4[0], 1, s4[2], s4[3]];
        Ok((reps_stacked(&k, s)?, s))
    } else {
        Ok((reps_stacked(z, s4)?, s4))
    }
}

/// `(S, C, H, W)` (or `(S, H, W)`) complex as `(2C, H, W, S)` real `[Re c0, Im c0, ..]`: one
/// permute of the interleaved reals `(S, C, H, W, 2)` to `(C, 2, H, W, S)`.
pub(super) fn reps_stacked<T: Real + PlaneElem>(z: &[Complex<T>], s: [usize; 4]) -> Result<Vec<T>>
where
    Complex<T>: PlaneElem,
{
    let [n, c, h, w] = s;
    let reals = cast::<T>(as_bytes(z), 2 * z.len())?;
    let mut out = vec![T::ZERO; 2 * z.len()];
    permute_threads(reals, &[n, c, h, w, 2], &[1, 4, 2, 3, 0], &mut out, 1)?;
    Ok(out)
}

/// `acquired_pe_support` of the `(S, C, H, W)` input before the combine (`support_volume`).
fn acquired_support<T: Real + PlaneElem>(
    z: &[Complex<T>],
    s: [usize; 4],
    last: bool,
) -> Result<Image<'static>> {
    let [n, _, h, w] = s;
    let lines = acquired::lines_slice_major(z, s, last);
    let plane = acquired::support_plane(&lines, [h, w, n], last, 1u8, 0u8);
    Image::new(
        Array::owned(&[1, h, w, n], plane)?,
        None,
        Kind::Label,
        Domain::Image,
    )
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

/// The owner's note when some but not all repetitions loaded.
pub(super) fn partial_load(context: &str, l: &Linked) -> Vec<String> {
    if l.failures.is_empty() {
        return Vec::new();
    }
    let (n_paths, n, k) = (l.n_links, l.n_links as f64, l.arrays.len() as f64);
    vec![format!(
        "[M4Raw] {context}: {} of {n_paths} repetitions unreadable — the NEX target is an \
         average of {k}, so its SNR boost is sqrt({k})={:.2}, not sqrt({n_paths})={:.2}. \
         Failures: {}",
        l.failures.len(),
        k.sqrt(),
        n.sqrt(),
        l.failures.join("; ")
    )]
}

/// One repetition group (the links `role` of `e`, read into `l`): its input drawn and moved to
/// the front, every other repetition registered onto it; the drawn link and where the shifts came
/// from (`computed`: estimated once per loaded tuple, `store`: the entry's).
pub(super) fn group<T>(
    idx: usize,
    e: &Entry,
    m: &M4Raw,
    (l, role): (Linked, &str),
    context: String,
    key: &Key,
) -> Result<(Reps<T>, usize, Option<&'static str>)>
where
    T: FftReal + Real + PlaneElem,
    Complex<T>: PlaneElem,
{
    let (o, plan) = (&m.options, &m.plan);
    let mut reps = Reps::<T>::new(l.arrays, l.positions, l.n_links, context)?;
    // Estimated in load order, before the input moves to the front (the shifts are relative to it).
    let estimated = if o.estimate && reps.reps.len() > 1 {
        let sliced = e.slice.is_some();
        let all = rep_paths(e, role);
        let paths = (reps
            .loaded
            .iter()
            .map(|&p| all.get(p).map(|s| (*s).to_owned())))
        .collect::<Option<Vec<_>>>()
        .ok_or_else(|| Error::Value(format!("{}: a loaded repetition has no link", e.path)))?;
        Some(
            m.shifts
                .get_or(sliced, paths, || estimate_shifts(e, role, &reps, plan))?,
        )
    } else {
        None
    };
    let (k, j) = draw(o.draw, o.target, key, idx, reps.reps.len())?;
    let link = reps.loaded[k];
    reps.put_first(k, j);
    let source = match estimated {
        Some(all) => {
            super::m4raw_stores::apply(&mut reps, &all, k)?;
            Some("computed")
        }
        None => super::m4raw_stores::register(e, role, o.registration, &mut reps, link)?
            .then_some("store"),
    };
    Ok((reps, link, source))
}

fn build<T>(idx: usize, e: &Entry, m: &M4Raw, l: Linked, context: String, key: &Key) -> Result<Item>
where
    T: FftReal + Real + PlaneElem,
    Complex<T>: Elem<R = T> + PlaneElem,
{
    let (o, plan) = (&m.options, &m.plan);
    let mut notes = partial_load(&with_slice(&context, e), &l);
    let (mut reps, link, shift_source) = group::<T>(idx, e, m, (l, "rep"), context, key)?;
    let (maps_read, maps) = super::coil_maps::m4raw(e, o.coil_maps, &reps.shape)?;
    let (mut tgt, declined) = target(&reps, o)?;
    if let Some(n) = declined {
        notes.push(format!("loo_declined:{n}"));
    }
    // The split replaces the input by its first half; the acquired repetition is kept for
    // `input_measured`.
    let split = match &m.split {
        Some(sp) => Some(sp.halves(idx, e, &reps, maps_read.as_ref(), key)?),
        None => None,
    };
    let mut split_stack = None;
    let mut measured = None;
    if let Some((first, second)) = split {
        let acquired = std::mem::replace(&mut reps.reps[0], first);
        let second = std::rc::Rc::new(second);
        if o.stack {
            split_stack = Some(vec![second]);
        } else {
            tgt = Some(Served::Own(second));
        }
        measured = m.split.as_ref().filter(|sp| sp.measured).map(|_| acquired);
    }
    let tgt_view = match &tgt {
        Some(Served::Input) => Some(reps.input()),
        Some(Served::Own(t)) => Some(t.as_slice()),
        None => None,
    };
    let mut ex = extras(&reps, o, tgt_view)?;
    if split_stack.is_some() {
        ex.stack = split_stack;
    }
    let rss = o.rss && reps.coils.is_some();
    if o.rss && o.pe_last.is_some() && reps.coils.is_none() {
        // The owner drops `acquired_pe_support` here without notice (rule 3: raise instead).
        return Err(Error::Value(format!(
            "[M4Raw] {}: phase_encode_axis under coil_processing_mode='rss' serves \
             acquired_pe_support from coil-resolved k-space only, and this k-space has no coil axis",
            reps.context
        )));
    }
    let s4 = reps.shape4();
    let serve = |z: &[Complex<T>]| served(z, s4, rss);
    let mut slots: Vec<(String, Slot<'static>)> = Vec::new();
    let mut links = Vec::new();
    let mut order = Vec::new();
    let image = |v: Vec<T>, shape: &[usize]| float_image(Array::owned(shape, v)?, plan);
    let put =
        |name: &str, z: &[Complex<T>], slots: &mut Vec<(String, Slot<'static>)>| -> Result<()> {
            let (v, s) = serve(z)?;
            slots.push((name.into(), image(v, &[2 * s[1], s[2], s[3], s[0]])?));
            Ok(())
        };
    // The input is served once: its bytes also open the repetition stack or stand for a
    // target equal to it (a copy, never a second combine).
    let (input, si) = serve(reps.input())?;
    let ishape = [2 * si[1], si[2], si[3], si[0]];
    let mut stacked = None;
    let mut target_copy = None;
    match (&tgt, &ex.stack) {
        (_, Some(stack)) => {
            let mut parts = Vec::with_capacity(input.len() * (1 + stack.len()));
            parts.extend_from_slice(&input);
            let mut shape = ishape;
            for z in stack {
                let (v, s) = serve(z)?;
                shape[0] += 2 * s[1];
                parts.extend(v);
            }
            stacked = Some((parts, shape));
        }
        (Some(Served::Input), None) => target_copy = Some(input.clone()),
        _ => {}
    }
    slots.push(("input".into(), image(input, &ishape)?));
    order.extend(["input".to_owned(), "measured_kspace".to_owned()]);
    links.push(Link::shared("measured_kspace", "input"));
    match (&tgt, stacked) {
        (_, Some((parts, shape))) => {
            slots.push((
                "kspace_reps".into(),
                float_image(Array::owned(&shape, parts)?, plan)?,
            ));
            order.push("kspace_reps".into());
        }
        (Some(t), None) => {
            match (t, target_copy) {
                (Served::Own(t), _) => put("target", t, &mut slots)?,
                (Served::Input, Some(v)) => slots.push(("target".into(), image(v, &ishape)?)),
                (Served::Input, None) => {
                    return Err(Error::Runtime(
                        "[M4Raw] the input target was not copied".into(),
                    ));
                }
            }
            order.extend(["target".to_owned(), "kspace".to_owned()]);
            links.push(Link::shared("kspace", "target"));
        }
        (None, None) => {
            return Err(Error::Value(
                "[M4Raw] no target and no repetition stack".into(),
            ));
        }
    }
    for (name, z) in &ex.images {
        put(name, z, &mut slots)?;
        order.push(name.clone());
        if let Some(flag) = ex.flags.iter().find(|(after, _, _)| after == name) {
            slots.push((flag.1.clone(), Slot::Meta(Meta::Bool(flag.2))));
            order.push(flag.1.clone());
        }
    }
    if let Some(z) = &measured {
        put("input_measured", z.as_slice(), &mut slots)?;
        order.push("input_measured".into());
    }
    for (name, slot) in maps {
        order.push(name.clone());
        slots.push((name, slot));
    }
    stamp(&mut slots, &mut order, &stamps(e, o, link)?);
    super::m4raw_stores::covariance(&mut slots)?;
    if let Some(last) = o.pe_last.filter(|_| rss) {
        let support = acquired_support(reps.input(), s4, last)?;
        let added = [("acquired_pe_support".into(), Slot::Image(support))];
        insert_before(&mut slots, &mut order, "slice_index", added);
    }
    if let Some(source) = shift_source {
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

/// Item `idx` of entry `e`.
fn item(idx: usize, e: &Entry, m: &M4Raw, key: &Key) -> Result<Item> {
    if let Some(layout) = &m.cross {
        return super::m4raw_cross::item(idx, e, m, layout, key);
    }
    let get = |p: &str| read_rep(p, e, &m.plan);
    let l = read_links(e, "rep", "kspace", Missing::Note, get)?;
    let contrast = match e.meta.iter().find(|(k, _)| k == "contrast") {
        Some((_, Meta::Str(c))) => c.as_str(),
        _ => "UNKNOWN",
    };
    let context = format!("idx={idx} contrast={contrast}");
    if l.arrays.is_empty() {
        return Err(skip(format!(
            "[M4Raw] {}: all {} repetition files failed to load. Failures: {}",
            with_slice(&context, e),
            l.n_links,
            l.failures.join("; ")
        )));
    }
    by_complex!(
        l.arrays[0].dtype(),
        "M4Raw k-space held as",
        |T| build::<T>(idx, e, m, l, context, key)
    )
}

/// `_group_shifts` with no store: the loaded group's shifts in load order, estimated on the
/// registration window (the central slices of each repetition; a slice entry reads them from disk).
fn estimate_shifts<T>(
    e: &Entry,
    role: &str,
    reps: &Reps<T>,
    plan: &PrecisionPlan,
) -> Result<Vec<(f64, f64)>>
where
    T: FftReal + Real + PlaneElem,
    Complex<T>: PlaneElem,
{
    let [s, c, h, w] = reps.shape4();
    let threads = super::super::core::scoped_par::threads()?;
    if e.slice.is_none() {
        let win = window(s);
        let stride = c * h * w;
        let volumes: Vec<Vec<Complex<T>>> = reps
            .reps
            .iter()
            .map(|r| r[win.start * stride..win.end * stride].to_vec())
            .collect();
        return group_shifts(&volumes, [win.len(), c, h, w], threads);
    }
    let paths = rep_paths(e, role);
    let Some(shape) = paths.get(reps.loaded[0]).and_then(|p| kspace_shape(p)) else {
        return Err(Error::Value(format!(
            "{}: no kspace shape to register on",
            e.path
        )));
    };
    let win = window(shape[0]);
    let mut volumes = Vec::with_capacity(reps.loaded.len());
    for &pos in &reps.loaded {
        let path = paths[pos];
        let mut vol = Vec::with_capacity(win.len() * c * h * w);
        for sl in win.clone() {
            let got = read(path, Some(sl as i64), "kspace").map_err(|err| {
                skip(format!(
                    "[M4Raw] {path}: slice {sl} the registration reads failed: {err}"
                ))
            })?;
            let Some(a) = got else {
                return Err(skip(format!("[M4Raw] {path}: slice {sl} has no kspace")));
            };
            let one = held(a, Some(sl as i64), plan)?;
            vol.extend(
                Reps::<T>::new(vec![one], vec![0], 1, path.to_owned())?
                    .reps
                    .swap_remove(0),
            );
        }
        volumes.push(vol);
    }
    group_shifts(&volumes, [win.len(), c, h, w], threads)
}

/// The entry's repetition paths linked as `role`, in link order (`Reps::loaded` indexes them).
fn rep_paths<'e>(e: &'e Entry, role: &str) -> Vec<&'e str> {
    e.links
        .iter()
        .filter(|(r, _)| r == role)
        .map(|(_, p)| p.as_str())
        .collect()
}

/// `M4RawRepetitionDataset`'s single-contrast route: its target and extras options and precision
/// plan. The owner's record pass reads the header shapes; `derive` adds each linked file's
/// `kspace` storage layout for the read plan.
pub struct M4Raw {
    pub(super) options: Options,
    pub(super) plan: PrecisionPlan,
    /// `r2r` / `nullspace_r2r`: how the input repetition is split.
    split: Option<super::m4raw_split::Split>,
    /// The cross-contrast route (`single_contrast=False`): the layout of the pair.
    cross: Option<super::m4raw_cross::Layout>,
    substitute: bool,
    /// `vendor_ids`: each entry carries the last stamp `vendor_id`.
    vendor: bool,
    pub(super) shifts: super::m4raw_memo::ShiftMemo,
}

/// The owner's retry bound in `__getitem__` on a substituting split.
const RETRIES: usize = 5;

/// `retry_step`: how far the probe moves to leave a skipped entry's group (its slice count for a
/// slice entry, one for a group entry).
pub(super) fn retry_step(index: &Index, e: &Entry) -> usize {
    match e.slice {
        None => 1,
        // The owner's `num_slices`: the records of this entry's files (`group` is the patient).
        Some(_) => index
            .entries
            .iter()
            .filter(|x| x.path == e.path)
            .count()
            .max(1),
    }
}

/// `__getitem__` of a substituting split: a skipped group is noted and the probe moves on, at
/// most `RETRIES` groups; the served item carries the notes first. Every group skipped raises the
/// owner's systemic-failure error.
pub(super) fn substitute<T>(
    index: &Index,
    i: usize,
    get: impl Fn(usize) -> Result<T>,
    served: impl FnOnce(T, Vec<String>) -> T,
) -> Result<T> {
    let n = index.len();
    let attempts = RETRIES.min(n);
    let mut probe = i;
    let mut notes = Vec::new();
    for attempt in 0..attempts {
        let p = probe % n;
        match get(p) {
            Ok(item) => return Ok(served(item, notes)),
            Err(Error::Skip(why)) => {
                notes.push(format!(
                    "[M4Raw] Skipping idx={p} (attempt {}/{attempts}): {why}",
                    attempt + 1
                ));
                probe += retry_step(index, index.entry(p)?);
            }
            Err(e) => return Err(e),
        }
    }
    Err(Error::Runtime(format!(
        "[M4Raw] All {attempts} retries exhausted for idx={i}: every probed repetition group \
         raised _SkipSampleError. This is a systemic data-loading failure (check data.data_root \
         resolves on this host, the manifest is present, and the k-space files are readable) — \
         refusing to substitute a zero-filled sample and train on garbage."
    )))
}

impl Family for M4Raw {
    fn parse(o: &Opts<'_>) -> Result<Self> {
        let plan = o.precision()?;
        let options = Options::parse(o)?;
        Ok(M4Raw {
            split: super::m4raw_split::Split::parse(o, &options)?,
            cross: super::m4raw_cross::Layout::parse(o, &options)?,
            options,
            plan,
            substitute: o.given("substitute_unreadable_groups")
                && o.flag("substitute_unreadable_groups")?,
            vendor: super::m4raw_vendor::parse(o)?,
            shifts: Default::default(),
        })
    }

    fn derive(&self, entries: &mut [Entry]) -> Result<()> {
        super::m4raw_vendor::check(entries, self.vendor)?;
        let roles = ["rep", "source", "target"];
        super::read_layout::derive_layouts(entries, &roles, "kspace")
    }

    fn draws(&self) -> bool {
        self.options.draw != InputDraw::First || self.split.is_some()
    }

    fn item(&self, i: usize, e: &Entry, key: &Key) -> Result<Item> {
        item(i, e, self, key).map(super::m4raw_vendor::last)
    }

    fn item_at(&self, index: &Index, i: usize, key: &Key) -> Result<Item> {
        let e = index.entry(i)?;
        if !self.substitute {
            return self.item(i, e, key).map_err(|x| match x {
                Error::Skip(why) => Error::Runtime(format!(
                    "[M4Raw] idx={i} is unreadable and this split does not substitute groups \
                     (validation/test): {why}"
                )),
                x => x,
            });
        }
        substitute(
            index,
            i,
            |p| self.item(p, index.entry(p)?, key),
            |mut item, notes| {
                item.notes.splice(0..0, notes);
                item
            },
        )
    }
}
