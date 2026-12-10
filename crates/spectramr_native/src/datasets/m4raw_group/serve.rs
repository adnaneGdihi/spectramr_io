//! One M4Raw repetition group served as a private group (`sample::repetition`) for the head stages,
//! by both routes (`repetitions` the single, `cross` each side of a pair). The source reads and
//! decides; the heads compute.
//!
//! In the owner's order: the shape and dtype checks, the stack in load order, what registration
//! reads (under `nex_shifts: estimate`, for at least two repetitions, the file tokens and on a
//! slice entry the window, unless the registering head already keeps those files' shifts), the
//! route's input draw, the store's shifts (whose partial-load refusal is the store's), the route's
//! step before the decision (the single route's coil maps), then the target decision
//! (`options::decide`: its skips, refusals and the leave-one-out note). The served order is
//! the drawn input first, then the others in load order; under `rep_pair` the target's served
//! position is stamped `p_pair`.
//!
//! Peak memory: the group's stack, and on a miss a slice entry's window.

use super::super::super::core::error::{Error, Result};
use super::super::super::kernels::math::Real;
use super::super::super::sample::array::PlaneElem;
use super::super::super::sample::repetition::{
    AS_INPUT, CONTEXT, EXCLUDE, FILES, INCLUDE, LOO, ORDER, PAIR, SHIFTS, STACK, TargetMode,
    WINDOW, key,
};
use super::super::super::sample::{Entry as Slot, Meta};
use super::super::index::Entry;
use super::super::steps::image_slot;
use super::options::{Decision, decide};
use super::repetitions::M4Raw;
use super::stack::Read;
use super::stores::served_shifts;
use super::window::{known_files, read_window, tokens};
use num_complex::Complex;

/// The group's links `role`, served under prefix `p`, with the owner's repetition `context`.
pub struct Side<'a> {
    pub role: &'a str,
    pub p: &'a str,
    pub context: String,
}

/// What the source served: whether the files carry a coil axis, the loaded and linked counts, and
/// the target decision.
pub struct Served {
    pub coil_axis: bool,
    pub n: usize,
    pub n_paths: usize,
    pub decision: Decision,
}

/// The served order of `n` loaded repetitions, the input `k` first, and the `rep_pair` target's
/// served position.
pub type Drawn = (Vec<usize>, usize);

pub type Sink<'s> = (&'s mut Vec<(String, Slot<'static>)>, &'s mut Vec<String>);

/// Serves one group; `draw` gives the served order of `n` loaded repetitions, `before` runs on one
/// repetition's shape right before the decision.
pub fn serve<T>(
    e: &Entry,
    m: &M4Raw,
    ((l, parts), side): (Read, Side<'_>),
    draw: impl FnOnce(usize) -> Result<Drawn>,
    before: impl FnOnce(&[usize]) -> Result<()>,
    (slots, notes): Sink<'_>,
) -> Result<Served>
where
    T: Real + PlaneElem,
    Complex<T>: PlaneElem,
{
    let (o, Side { role, p, context }) = (&m.options, side);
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
    if o.estimate && n >= 2 {
        let t = tokens(e, role, &l.positions)?;
        let window = match e.slice {
            None => None,
            Some(_) if known_files(m.known.get(), &t) => Some(Slot::Meta(Meta::None)),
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
    let (order, pair) = draw(n)?;
    if !o.estimate
        && let Some(all) = served_shifts(e, role, o.registration, (n, n_paths), &context)?
    {
        let values = all.iter().flat_map(|&(y, x)| [y, x]).collect();
        let shifts = Meta::Floats {
            shape: vec![n, 2],
            values,
            f32: false,
        };
        put(SHIFTS, Slot::Meta(shifts));
    }
    before(&shape)?;
    let first = l.positions.first() == Some(&0);
    let (decision, declined) = decide(n, first, n_paths, &context, o)?;
    if let Some(n) = declined {
        notes.push(format!("loo_declined:{n}"));
    }
    let loo = match decision {
        Decision::Input => AS_INPUT,
        Decision::Stack => STACK,
        Decision::Value { exclude: true } => EXCLUDE,
        Decision::Value { exclude: false } => INCLUDE,
    };
    put(LOO, Slot::Meta(Meta::Str(loo.into())));
    if o.target == TargetMode::RepPair {
        put(PAIR, Slot::Meta(Meta::Int(pair as i64)));
    }
    let served = order.iter().map(|&i| Meta::Int(i as i64)).collect();
    put(ORDER, Slot::Meta(Meta::List(served)));
    put(CONTEXT, Slot::Meta(Meta::Str(context)));
    let stacked = stack.reshaped(&[n * s4[0], c, s4[2], s4[3]])?;
    slots.push((p.to_owned(), image_slot(stacked)?));
    Ok(Served {
        coil_axis,
        n,
        n_paths,
        decision,
    })
}

/// The undrawn order: load order, `rep_pair`'s target at served position 1.
pub fn undrawn(n: usize) -> Result<Drawn> {
    Ok(((0..n).collect(), 1))
}

/// The owner's note when some but not all repetitions loaded.
pub fn partial_load<A>(context: &str, l: &super::super::steps::Linked<A>) -> Vec<String> {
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
