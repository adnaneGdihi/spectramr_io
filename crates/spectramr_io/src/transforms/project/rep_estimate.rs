//! `RepetitionRegister`'s estimate source: a group's translations estimated on its registration
//! window (`kernels::repetition::register`), in load order, and kept for the stage's life.
//!
//! The window is the central slices of each repetition, cut from the stack on a group entry, or the
//! source's `p_window` `(N S_w, C, H, W)` on a slice entry (the source reads it; a stage opens no
//! file). [`ShiftMemo`] keys an estimate on the route (whether a window was served) and the loaded
//! files' identity tokens in load order (`p_files`; `FileId::token`), so a rewritten file is a new
//! key. A `None` token (a file the source could not identify) is not keyed: that estimate runs and
//! is not kept. A lookup and an insert lock the map; the estimate runs outside the lock, so threads
//! missing one key at once each estimate and the first insert wins; every result is the same bytes.
//! An `Err` is not kept. Memory: one entry per distinct loaded tuple, `N x (16 + token)` bytes.

use super::super::super::core::dtype::DType;
use super::super::super::core::error::{Error, Result};
use super::super::super::kernels::fft::FftReal;
use super::super::super::kernels::math::Real;
use super::super::super::kernels::repetition::register::{group_shifts, window};
use super::super::super::sample::Array;
use super::super::super::sample::array::PlaneElem;
use super::super::super::sample::repetition::{FILES, KnownShifts, WINDOW, key};
use super::super::super::sample::subject::{Entry, Meta, Subject};
use num_complex::Complex;
use std::collections::HashMap;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};

type Shifts = Arc<[(f64, f64)]>;
type Held = HashMap<(bool, Vec<String>), Shifts>;

/// One stage's estimated shifts by route and loaded tuple; see the module doc.
#[derive(Default)]
pub struct ShiftMemo {
    held: Mutex<Held>,
    estimates: AtomicUsize,
}

impl ShiftMemo {
    fn lock(&self) -> Result<MutexGuard<'_, Held>> {
        self.held
            .lock()
            .map_err(|_| Error::Runtime("the repetition shift memo was poisoned".into()))
    }

    /// How many times an estimate ran.
    pub fn estimates(&self) -> usize {
        self.estimates.load(Ordering::Relaxed)
    }

    /// The kept shifts of `tokens` on route `sliced`, else `estimate()`, kept when every token is.
    pub fn get_or(
        &self,
        sliced: bool,
        tokens: Vec<Option<String>>,
        estimate: impl FnOnce() -> Result<Vec<(f64, f64)>>,
    ) -> Result<Shifts> {
        let key = tokens
            .into_iter()
            .collect::<Option<Vec<String>>>()
            .map(|t| (sliced, t));
        if let Some(k) = &key
            && let Some(s) = self.lock()?.get(k)
        {
            return Ok(s.clone());
        }
        self.estimates.fetch_add(1, Ordering::Relaxed);
        let s: Shifts = estimate()?.into();
        let Some(k) = key else {
            return Ok(s);
        };
        Ok(self.lock()?.entry(k).or_insert(s).clone())
    }
}

impl KnownShifts for ShiftMemo {
    fn known(&self, tokens: &[Option<String>]) -> bool {
        let Some(t) = tokens.iter().cloned().collect::<Option<Vec<String>>>() else {
            return false;
        };
        self.lock().is_ok_and(|h| h.contains_key(&(true, t)))
    }
}

/// `p_files`, removed: one token per repetition, `None` for one the source could not identify.
pub fn take_tokens(s: &mut Subject<'_>, p: &str, n: usize) -> Result<Vec<Option<String>>> {
    let got = s.remove(&key(p, FILES)).ok();
    tokens_of(p, n, got.as_ref())
}

/// The tokens a served `p_files` entry states, as [`take_tokens`] (`None`: not served). One
/// owner for the host and the device description.
pub fn tokens_of(p: &str, n: usize, got: Option<&Entry<'_>>) -> Result<Vec<Option<String>>> {
    let k = key(p, FILES);
    let bad = || Error::Value(format!("{k:?} must hold {n} file tokens (text or None)"));
    let Some(Entry::Meta(Meta::List(v))) = got else {
        return Err(Error::Value(format!(
            "RepetitionRegister source 'estimate' needs {k:?}: the group {p:?} was served without \
             its file tokens"
        )));
    };
    if v.len() != n {
        return Err(bad());
    }
    v.iter()
        .map(|m| match m {
            Meta::Str(t) => Ok(Some(t.clone())),
            Meta::None => Ok(None),
            _ => Err(bad()),
        })
        .collect()
}

/// The window volumes of `n` repetitions: `(window, [S_w, C, H, W])`.
fn volumes<T>(
    z: &[Complex<T>],
    n: usize,
    [s, c, h, w]: [usize; 4],
    win: std::ops::Range<usize>,
) -> (Vec<Vec<Complex<T>>>, [usize; 4])
where
    Complex<T>: Copy,
{
    let plane = c * h * w;
    let v = (0..n)
        .map(|i| z[(i * s + win.start) * plane..(i * s + win.end) * plane].to_vec())
        .collect();
    (v, [win.len(), c, h, w])
}

fn estimate_as<T>(
    stack: &[Complex<T>],
    win: Option<&[Complex<T>]>,
    n: usize,
    s4: [usize; 4],
) -> Result<Vec<(f64, f64)>>
where
    T: FftReal + Real,
    Complex<T>: PlaneElem,
{
    let threads = super::super::super::core::scoped_par::threads()?;
    let (vols, shape) = match win {
        None => volumes(stack, n, s4, window(s4[0])),
        Some(wz) => {
            let [_, c, h, w] = s4;
            let sw = wz.len() / (n * c * h * w).max(1);
            if sw == 0 || sw * n * c * h * w != wz.len() {
                return Err(Error::Value(format!(
                    "RepetitionRegister: the registration window holds {} values, not N S_w C H W \
                     for N={n}, (C, H, W)={:?}",
                    wz.len(),
                    [c, h, w]
                )));
            }
            volumes(wz, n, [sw, c, h, w], 0..sw)
        }
    };
    group_shifts(&vols, shape, threads)
}

#[cfg(test)]
#[path = "tests_rep_estimate.rs"]
mod tests;

type Window<'a> = (bool, Option<Array<'a>>);

/// `p_window` removed: whether the source served one (a slice entry's route), and the window held
/// as `dt`, or None when the source found its shifts known (`KnownShifts`) and read none.
pub fn take_window<'a>(s: &mut Subject<'a>, p: &str, dt: DType) -> Result<Window<'a>> {
    let wk = key(p, WINDOW);
    if !s.contains(&wk) {
        return Ok((false, None));
    }
    let im = match s.remove(&wk)? {
        Entry::Image(im) => im,
        Entry::Meta(Meta::None) => return Ok((true, None)),
        _ => return Err(Error::Value(format!("{wk:?} must be an image or None"))),
    };
    if im.data().dtype() != dt {
        return Err(Error::Value(format!(
            "{wk:?} is held as {}, its group as {}",
            im.data().dtype().name(),
            dt.name()
        )));
    }
    Ok((true, Some(im.into_data())))
}

/// The group's shifts in load order, estimated on the window: `win`, else cut from `stack`
/// `(N S, C, H, W)`, `s4` one repetition's `(S, C, H, W)`.
pub fn estimate(
    stack: &Array<'_>,
    win: Option<&Array<'_>>,
    n: usize,
    s4: [usize; 4],
) -> Result<Vec<(f64, f64)>> {
    match stack.dtype() {
        DType::C64 => estimate_as::<f32>(stack.view()?, win.map(|a| a.view()).transpose()?, n, s4),
        _ => estimate_as::<f64>(stack.view()?, win.map(|a| a.view()).transpose()?, n, s4),
    }
}
