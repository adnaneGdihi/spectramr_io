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
//!   owner's `IndexError`); the acquired fraction (pixels with a non-zero coil sum of `|k|`) in
//!   float32; a non-zero fit moves it (`ifft2c`, `kernels::shift::fourier_shift` on every coil,
//!   `fft2c`, as the owner); served as the private k-space `specs_m4raw::REP_INPUTS[j]` or
//!   `REP_TARGETS[j]` `(C, H, W, 1)`, the six `sqrt(sigma2)` in that key order as `SIGMA_ROOT`.
//! - The heads (`specs_m4raw`) make the noise-unit RSS and `input`, `target` `(3, H, W, 1)` as
//!   float; `noise_power` float32 `(3,)`, each the target's acquired fraction times its coil count
//!   (the owner's `float(f) * C`, then `torch.tensor`).
//!
//! Equivalence: allclose (FFTs, SLEEF against glibc `cos`/`sin` in the ramp);
//! `noise_power` bitwise. Peak memory: the six repetitions' slices.

use super::super::core::error::{Error, Result};
use super::super::kernels::fft::{Dir, FftReal, fft2c};
use super::super::kernels::math::Real;
use super::super::kernels::math::elem::Elem;
use super::super::kernels::shift::fourier_shift;
use super::super::sample::array::PlaneElem;
use super::super::sample::precision::PrecisionPlan;
use super::super::sample::{Array, Entry as Slot, Meta, Subject};
use super::family::{Family, Key};
use super::index::Entry;
use super::item::Item;
use super::m4raw_draw::drawn_pair;
use super::m4raw_triplet::{held_slice, private_kspace};
use super::options::Options;
use super::specs_m4raw::{REP_INPUTS, REP_TARGETS, SIGMA_ROOT};
use super::steps::{by_complex, stamp};
use num_complex::Complex;
use std::path::Path;

pub const OP_PAIR: &str = "m4raw_rep_triplet.pair";
const ROLES: [&str; 3] = ["T1", "T2", "FLAIR"];

/// One repetition's k-space `(C, H, W)` in the held dtype, moved by `fit`, acquired fraction, and
/// coil count.
fn image<T>(a: Array<'static>, fit: (f64, f64)) -> Result<(Array<'static>, f32, usize)>
where
    T: FftReal + Real + PlaneElem,
    Complex<T>: Elem<R = T> + PlaneElem,
{
    let [c, h, w] = <[usize; 3]>::try_from(a.shape())
        .map_err(|_| Error::Value("a k-space slice is (coils, H, W)".into()))?;
    let mut z = a.view::<Complex<T>>()?.to_vec();
    let mut hit = 0usize;
    for p in 0..h * w {
        let mut sum = T::ZERO;
        for coil in 0..c {
            let v = z[coil * h * w + p];
            sum = sum + <T as Real>::hypot(v.re, v.im);
        }
        hit += usize::from(sum > T::ZERO);
    }
    let acquired = hit as f32 / (h * w) as f32;
    if fit.0 != 0.0 || fit.1 != 0.0 {
        fft2c(&mut z, (h, w, 1), Dir::Inverse, 1)?;
        fourier_shift(&mut z, (h, w), &vec![(fit.0 as f32, fit.1 as f32); c], 1)?;
        fft2c(&mut z, (h, w, 1), Dir::Forward, 1)?;
    }
    Ok((Array::owned(&[c, h, w], z)?, acquired, c))
}

/// `_image` of repetition `path` at slice `s` under `fit` `(dy, dx, offset)`, before its RSS.
fn repetition(
    path: &str,
    s: i64,
    fit: &[f64],
    plan: &PrecisionPlan,
) -> Result<(Array<'static>, f32, usize)> {
    let offset = fit[2] as i64;
    if s - offset < 0 {
        let name = Path::new(path)
            .file_name()
            .map_or(path.into(), |n| n.to_string_lossy());
        return Err(Error::Index(format!(
            "{name}: slice {s} with registration offset {offset} is negative"
        )));
    }
    let a = held_slice(path, Some(s - offset), plan)?;
    by_complex!(a.dtype(), "M4Raw k-space held as", |T| image::<T>(
        a,
        (fit[0], fit[1])
    ))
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

impl Family for RepTriplet {
    fn parse(o: &Options<'_>) -> Result<Self> {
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

    fn draws(&self) -> bool {
        self.drawn
    }

    fn item(&self, i: usize, e: &Entry, key: &Key) -> Result<Item> {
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
        let (mut xs, mut ys, mut noise) = (Vec::new(), Vec::new(), Vec::new());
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
            xs.push(repetition(&e.links[la].1, s, fit, &self.plan)?.0);
            let (y, acquired, coils) = repetition(&e.links[lb].1, s, fit, &self.plan)?;
            ys.push(y);
            sx.push(sigma[la]);
            sy.push(sigma[lb]);
            noise.push(f64::from((f64::from(acquired) * coils as f64) as f32));
        }
        let mut slots = Vec::with_capacity(9);
        served(&REP_INPUTS, xs, &mut slots)?;
        served(&REP_TARGETS, ys, &mut slots)?;
        sx.extend(sy);
        let roots = Meta::Floats {
            shape: vec![6],
            values: sx,
            f32: false,
        };
        slots.push((SIGMA_ROOT.into(), Slot::Meta(roots)));
        let power = Meta::Floats {
            shape: vec![3],
            values: noise,
            f32: true,
        };
        slots.push(("noise_power".into(), Slot::Meta(power)));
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
