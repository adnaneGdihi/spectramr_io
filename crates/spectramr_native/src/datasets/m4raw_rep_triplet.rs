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
//!   `fft2c`, as the owner); then the noise-unit RSS (`m4raw_triplet::series`).
//! - `input`, `target` `(3, H, W, 1)` as float; `noise_power` float32 `(3,)`, each the target's
//!   acquired fraction times its coil count (the owner's `float(f) * C`, then `torch.tensor`).
//!
//! Equivalence: allclose (FFTs, SLEEF against glibc `cos`/`sin` in the ramp, an RSS root);
//! `noise_power` bitwise. Peak memory: one repetition's slice and its image at a time, the stacks.

use super::super::core::dtype::DType;
use super::super::core::error::{Error, Result};
use super::super::kernels::fft::{Dir, FftReal, fft2c};
use super::super::kernels::math::Real;
use super::super::kernels::math::reduce::Magnitude;
use super::super::kernels::shift::fourier_shift;
use super::super::sample::array::PlaneElem;
use super::super::sample::precision::PrecisionPlan;
use super::super::sample::{Array, Domain, Entry as Slot, Image, Kind, Meta, Subject};
use super::coil::as_float;
use super::family::{Family, Key};
use super::index::Entry;
use super::item::Item;
use super::m4raw_draw::{ordered_pair, seed};
use super::m4raw_triplet::{held_slice, series};
use super::options::Options;
use super::steps::stamp;
use num_complex::Complex;
use std::path::Path;

pub const OP_PAIR: &str = "m4raw_rep_triplet.pair";
const ROLES: [&str; 3] = ["T1", "T2", "FLAIR"];

fn derived<'e>(e: &'e Entry, k: &str) -> Result<(&'e [usize], &'e [f64])> {
    match e.derived.iter().find(|(n, _)| n == k) {
        Some((_, Meta::Floats { shape, values, .. })) => Ok((shape.as_slice(), values.as_slice())),
        _ => Err(Error::Value(format!("{}: no derived {k}", e.path))),
    }
}

/// One repetition's noise-unit image `(H, W)` in the held dtype, acquired fraction, coil count.
fn image<T>(a: Array<'static>, fit: (f64, f64), sigma: f64) -> Result<(Array<'static>, f32, usize)>
where
    T: FftReal + Real + PlaneElem,
    Complex<T>: Magnitude<R = T> + PlaneElem,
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
    let rss = series::<T>(&Array::owned(&[c, h, w], z)?, sigma, 1.0)?;
    Ok((Array::owned(&[h, w], rss)?, acquired, c))
}

/// `_image` of repetition `path` at slice `s` under `fit` `(dy, dx, offset)`.
fn repetition(
    path: &str,
    s: i64,
    fit: &[f64],
    sigma: f64,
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
    match a.dtype() {
        DType::C64 => image::<f32>(a, (fit[0], fit[1]), sigma),
        DType::C128 => image::<f64>(a, (fit[0], fit[1]), sigma),
        d => Err(Error::Type(format!("M4Raw k-space held as {}", d.name()))),
    }
}

/// The three `(H, W)` images as one `(3, H, W, 1)` float image.
fn stacked(parts: Vec<Array<'static>>, plan: &PrecisionPlan) -> Result<Slot<'static>> {
    let (dt, shape) = (parts[0].dtype(), parts[0].shape().to_vec());
    if parts
        .iter()
        .any(|p| p.dtype() != dt || p.shape() != shape.as_slice())
    {
        return Err(Error::Runtime(
            "stack expects each tensor to be equal size (the contrasts' matrices differ)".into(),
        ));
    }
    let mut out = Array::zeros_of(dt, &[3, shape[0], shape[1], 1])?;
    let n = parts[0].nbytes();
    for (j, p) in parts.iter().enumerate() {
        out.bytes_mut()?[j * n..(j + 1) * n].copy_from_slice(p.bytes());
    }
    let x = as_float(out, plan)?;
    Ok(Slot::Image(Image::new(
        x,
        None,
        Kind::Scalar,
        Domain::Image,
    )?))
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

    fn derive(&self, _entries: &mut [Entry]) -> Result<()> {
        Ok(())
    }

    fn draws(&self) -> bool {
        self.drawn
    }

    fn item(&self, i: usize, e: &Entry, key: &Key) -> Result<Item> {
        let (fshape, fits) = derived(e, "fits")?;
        let (_, sigma) = derived(e, "sigma_root")?;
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
                let mut u = [0u64; 1];
                let op = format!("{OP_PAIR}.{role}");
                super::super::rng::Stream::from_seed(seed(key, None, i, &op)?).fill_below(
                    (at.len() * (at.len() - 1)) as u64,
                    0,
                    &mut u,
                )?;
                ordered_pair(at.len(), u[0] as usize)
            } else {
                (0, 1)
            };
            let fit = &fits[3 * j..3 * j + 3];
            let (la, lb) = (at[a], at[b]);
            xs.push(repetition(&e.links[la].1, s, fit, sigma[la], &self.plan)?.0);
            let (y, acquired, coils) = repetition(&e.links[lb].1, s, fit, sigma[lb], &self.plan)?;
            ys.push(y);
            noise.push(f64::from((f64::from(acquired) * coils as f64) as f32));
        }
        let mut slots = vec![
            ("input".to_owned(), stacked(xs, &self.plan)?),
            ("target".to_owned(), stacked(ys, &self.plan)?),
        ];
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
