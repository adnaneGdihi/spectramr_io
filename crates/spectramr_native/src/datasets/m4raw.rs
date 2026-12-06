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
//!   `target_alt`, the n2n stack) are `nex::phase_align` onto the input.
//! - `rss`: `coils::kspace::phase_reference_rss` on every served tensor of a coil volume; with
//!   `phase_encode_axis`, the input's acquired lines per slice before the combine as the uint8
//!   `acquired_pe_support` label `(1, H, W, S)` (`project::acquired`'s `lines`).
//! - Layout `_to_torchio_stacked`: `(S, C, H, W)` -> `(2C, H, W, S)` `[Re c0, Im c0, ..]`, as float.
//!
//! A skipped group raises the owner's validation-split `RuntimeError` text. Equivalence: bitwise
//! without a phase rotation or `rss`; allclose with them. Peak memory: the group's repetitions
//! plus the served tensors.

use super::super::core::dtype::DType;
use super::super::core::error::{Error, Result};
use super::super::kernels::fft::FftReal;
use super::super::kernels::math::Real;
use super::super::kernels::math::permute::permute_threads;
use super::super::kernels::math::reduce::Magnitude;
use super::super::sample::array::PlaneElem;
use super::super::sample::layout::complex_to_channel_stacked;
use super::super::sample::precision::PrecisionPlan;
use super::super::sample::{Array, Domain, Entry as Slot, Image, Kind, Meta, Subject};
use super::super::transforms::project::acquired;
use super::coil::as_float;
use super::family::{Family, Key};
use super::held::held_kspace;
use super::index::Entry;
use super::item::{Item, Link};
use super::m4raw_draw::{InputDraw, draw};
use super::m4raw_target::{Options, Reps, extras, target};
use super::options::Options as Opts;
use super::steps::{Linked, Missing, read, read_links, stamp};
use num_complex::Complex;

/// The skip the owner's `__getitem__` turns into its validation-split error.
pub(super) fn skip(idx: usize, why: String) -> Error {
    Error::Runtime(format!(
        "[M4Raw] idx={idx} is unreadable and this split does not substitute groups \
         (validation/test): {why}"
    ))
}

/// A read repetition held as complex, a slice read given its leading slice axis back.
fn held(a: Array<'static>, slice: Option<i64>, plan: &PrecisionPlan) -> Result<Array<'static>> {
    let a = held_kspace(a, plan)?;
    if slice.is_none() {
        return Ok(a);
    }
    let mut s = vec![1];
    s.extend_from_slice(a.shape());
    a.reshaped(&s)
}

/// `(S, C, H, W)` (or `(S, H, W)`) complex as `(2C, H, W, S)` real `[Re c0, Im c0, ..]`.
fn reps_stacked<T: Real + PlaneElem>(z: &[Complex<T>], s: [usize; 4]) -> Result<Vec<T>> {
    let [n, c, h, w] = s;
    let mut moved = vec![Complex::new(T::ZERO, T::ZERO); z.len()];
    permute_threads(z, &[n, c, h, w], &[1, 2, 3, 0], &mut moved, 1)?;
    let mut out = vec![T::ZERO; 2 * z.len()];
    complex_to_channel_stacked(&moved, &[c, h, w, n], 0, &mut out)?;
    Ok(out)
}

/// `acquired_pe_support` of the `(S, C, H, W)` input before the combine (`support_volume`).
fn acquired_support<T: Real + PlaneElem>(
    z: &[Complex<T>],
    s: [usize; 4],
    last: bool,
) -> Result<Image<'static>> {
    let [n, c, h, w] = s;
    let mut moved = vec![Complex::new(T::ZERO, T::ZERO); z.len()];
    permute_threads(z, &[n, c, h, w], &[1, 2, 3, 0], &mut moved, 1)?;
    let lines = acquired::lines(&moved, [h, w, n], last);
    let plane = acquired::support_plane(&lines, [h, w, n], last, 1u8, 0u8);
    Image::new(
        Array::owned(&[1, h, w, n], plane)?,
        None,
        Kind::Label,
        Domain::Image,
    )
}

/// What `load` gave: the repetitions, their link positions, the link count, the owner's notes.
struct Loaded {
    arrays: Vec<Array<'static>>,
    positions: Vec<usize>,
    n_paths: usize,
    notes: Vec<String>,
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

fn build<T>(
    idx: usize,
    e: &Entry,
    o: &Options,
    plan: &PrecisionPlan,
    l: Loaded,
    key: &Key,
) -> Result<Item>
where
    T: FftReal + Real + PlaneElem,
    Complex<T>: Magnitude<R = T> + PlaneElem,
{
    let contrast = match e.meta.iter().find(|(k, _)| k == "contrast") {
        Some((_, Meta::Str(c))) => c.clone(),
        _ => "UNKNOWN".into(),
    };
    let mut reps = Reps::<T>::new(
        l.arrays,
        l.positions,
        l.n_paths,
        format!("idx={idx} contrast={contrast}"),
    )?;
    let (k, j) = draw(o.draw, o.target, key, idx, reps.reps.len())?;
    let link = reps.loaded[k];
    reps.put_first(k, j);
    let maps = super::coil_maps::m4raw(e, o.coil_maps, &reps.shape)?;
    let registered = super::m4raw_stores::register(e, o.registration, &mut reps, link)?;
    let (tgt, declined) = target(&reps, o, idx)?;
    let mut notes = l.notes;
    if let Some(n) = declined {
        notes.push(format!("loo_declined:{n}"));
    }
    let ex = extras(&reps, o, idx, tgt.as_deref())?;
    let rss = o.rss && reps.coils.is_some();
    let s4 = reps.shape4();
    let served = |z: &[Complex<T>]| -> Result<(Vec<T>, [usize; 4])> {
        if rss {
            let k = super::super::coils::kspace::phase_reference_rss(z, s4, 1)?;
            let s = [s4[0], 1, s4[2], s4[3]];
            Ok((reps_stacked(&k, s)?, s))
        } else {
            Ok((reps_stacked(z, s4)?, s4))
        }
    };
    let mut slots: Vec<(String, Slot<'static>)> = Vec::new();
    let mut links = Vec::new();
    let mut order = Vec::new();
    let put =
        |name: &str, z: &[Complex<T>], slots: &mut Vec<(String, Slot<'static>)>| -> Result<()> {
            let (v, s) = served(z)?;
            let shape = [2 * s[1], s[2], s[3], s[0]];
            let a = as_float(Array::owned(&shape, v)?, plan)?;
            slots.push((
                name.into(),
                Slot::Image(Image::new(a, None, Kind::Scalar, Domain::Image)?),
            ));
            Ok(())
        };
    put("input", reps.input(), &mut slots)?;
    order.extend(["input".to_owned(), "measured_kspace".to_owned()]);
    links.push(Link::shared("measured_kspace", "input"));
    match (&tgt, &ex.stack) {
        (_, Some(stack)) => {
            let mut parts = Vec::new();
            let mut shape = [0usize; 4];
            for z in std::iter::once(reps.input()).chain(stack.iter().map(Vec::as_slice)) {
                let (v, s) = served(z)?;
                shape = [shape[0] + 2 * s[1], s[2], s[3], s[0]];
                parts.extend(v);
            }
            let a = as_float(Array::owned(&shape, parts)?, plan)?;
            slots.push((
                "kspace_reps".into(),
                Slot::Image(Image::new(a, None, Kind::Scalar, Domain::Image)?),
            ));
            order.push("kspace_reps".into());
        }
        (Some(t), None) => {
            put("target", t, &mut slots)?;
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
    for (name, slot) in maps {
        order.push(name.clone());
        slots.push((name, slot));
    }
    stamp(&mut slots, &mut order, &stamps(e, o, link)?);
    super::m4raw_stores::covariance(&mut slots)?;
    if let Some(last) = o.pe_last.filter(|_| rss) {
        let at = order
            .iter()
            .position(|k| k == "slice_index")
            .unwrap_or(order.len());
        order.insert(at, "acquired_pe_support".into());
        let support = acquired_support(reps.input(), s4, last)?;
        slots.push(("acquired_pe_support".into(), Slot::Image(support)));
    }
    if registered {
        // Every shift the plane applies comes from the store (a miss under `estimate` is refused).
        let at = order
            .iter()
            .position(|k| k == "slice_index")
            .unwrap_or(order.len());
        order.insert(at, "nex_shift_source".into());
        slots.push((
            "nex_shift_source".into(),
            Slot::Meta(Meta::Str("store".into())),
        ));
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
pub fn item(idx: usize, e: &Entry, o: &Options, plan: &PrecisionPlan, key: &Key) -> Result<Item> {
    let get = |p: &str| {
        read(p, e.slice, "kspace").and_then(|a| a.map(|a| held(a, e.slice, plan)).transpose())
    };
    let Linked {
        arrays,
        positions: loaded,
        n_links: n_paths,
        failures,
    } = read_links(e, "rep", "kspace", Missing::Note, get)?;
    let contrast = match e.meta.iter().find(|(k, _)| k == "contrast") {
        Some((_, Meta::Str(c))) => c.clone(),
        _ => "UNKNOWN".into(),
    };
    let mut context = format!("idx={idx} contrast={contrast}");
    if let Some(s) = e.slice {
        context += &format!(" slice={s}");
    }
    if arrays.is_empty() {
        return Err(skip(
            idx,
            format!(
                "[M4Raw] {context}: all {n_paths} repetition files failed to load. Failures: {}",
                failures.join("; ")
            ),
        ));
    }
    let mut notes = Vec::new();
    if !failures.is_empty() {
        let (n, k) = (n_paths as f64, arrays.len() as f64);
        notes.push(format!(
            "[M4Raw] {context}: {} of {n_paths} repetitions unreadable — the NEX target is an \
             average of {k}, so its SNR boost is sqrt({k})={:.2}, not sqrt({n_paths})={:.2}. \
             Failures: {}",
            failures.len(),
            k.sqrt(),
            n.sqrt(),
            failures.join("; ")
        ));
    }
    let dtype = arrays[0].dtype();
    let l = Loaded {
        arrays,
        positions: loaded,
        n_paths,
        notes,
    };
    match dtype {
        DType::C64 => build::<f32>(idx, e, o, plan, l, key),
        DType::C128 => build::<f64>(idx, e, o, plan, l, key),
        d => Err(Error::Type(format!("M4Raw k-space held as {}", d.name()))),
    }
}

/// `M4RawRepetitionDataset`'s single-contrast route: its target and extras options and precision
/// plan. Nothing is derived at build: the owner's record pass reads the header shapes.
pub struct M4Raw {
    options: Options,
    plan: PrecisionPlan,
}

impl Family for M4Raw {
    fn parse(o: &Opts<'_>) -> Result<Self> {
        let plan = o.precision()?;
        Ok(M4Raw {
            options: Options::parse(o)?,
            plan,
        })
    }

    fn derive(&self, _entries: &mut [Entry]) -> Result<()> {
        Ok(())
    }

    fn draws(&self) -> bool {
        self.options.draw != InputDraw::First
    }

    fn item(&self, i: usize, e: &Entry, key: &Key) -> Result<Item> {
        item(i, e, &self.options, &self.plan, key)
    }
}
