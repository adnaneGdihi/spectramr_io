//! The item of `M4RawTripletDataset` (`m4raw_triplet_dataset.py:128`): one valid slice of a
//! registered subject. The owner's constructor stays Python (headers, the noise fit, the
//! exclusions); each entry links the subject's T1, T2 and FLAIR files (`series`) and carries each
//! one's `sqrt(sigma2)` and `sqrt(nex)` as derived values.
//!
//! - Per series: the slice of `kspace` held as complex (`held_kspace`), its image-domain coil RSS
//!   (`coils::kspace::image_rss`), divided by `sqrt(sigma2)` then by `sqrt(nex)` in the data's
//!   precision, as the owner's two scalar divisions; stacked `(3, H, W, 1)` as float.
//! - `input` and `target` are two copies; the stamps follow in the owner's order.
//! - Views (`ContrastiveViews`): a fixed rotation `(i % 3, i % 3 + 1)`, or a pair drawn uniformly
//!   over the 6 ordered pairs, keyed on the draw scope's root and pass and the item (the owner
//!   draws from torch's global generator: distribution-only). `view_a`/`view_b` `(1, H, W)`, their
//!   contrast ids int64, before `subject_index`.
//!
//! Equivalence: allclose (an FFT and an RSS root). Peak memory: the three series' k-space slices
//! (all read before the first is reduced, so a read error raises before any work), one image at a
//! time, plus the stack.

use super::super::core::error::{Error, Result};
use super::super::kernels::fft::FftReal;
use super::super::kernels::math::Real;
use super::super::kernels::math::reduce::Magnitude;
use super::super::sample::array::PlaneElem;
use super::super::sample::precision::PrecisionPlan;
use super::super::sample::{Array, Entry as Slot, Meta, Subject};
use super::coil::as_float;
use super::family::{Family, Key};
use super::held::held_kspace;
use super::index::Entry;
use super::item::Item;
use super::m4raw_draw::drawn_pair;
use super::options::Options;
use super::steps::{by_complex, image_slot, insert_before, read, stamp};
use num_complex::Complex;

/// `ContrastiveViews`: none, the validation rotation, or a draw per item; the series' ids.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Views {
    None,
    Fixed([i64; 3]),
    Drawn([i64; 3]),
}

pub const OP_VIEWS: &str = "m4raw_triplet.views";

fn floats(e: &Entry, k: &str) -> Result<[f64; 3]> {
    match e.derived(k) {
        Some(Meta::Floats { values, .. }) if values.len() == 3 => {
            Ok([values[0], values[1], values[2]])
        }
        _ => Err(Error::Value(format!(
            "M4Raw triplet entry {}: derived {k} is not three floats",
            e.path
        ))),
    }
}

/// Slice `slice` of one series' `kspace`, held as complex `(coils, H, W)`.
pub(super) fn held_slice(
    path: &str,
    slice: Option<i64>,
    plan: &PrecisionPlan,
) -> Result<Array<'static>> {
    let a = read(path, slice, "kspace")?.ok_or_else(|| Error::Key(format!("{path}: 'kspace'")))?;
    let a = held_kspace(a, plan)?;
    if a.ndim() != 3 {
        return Err(Error::Value(format!(
            "{path}: a k-space slice of shape {:?} is not (coils, H, W)",
            a.shape()
        )));
    }
    Ok(a)
}

/// One series' noise-unit RSS `(H, W)`.
pub(super) fn series<T>(a: &Array<'static>, sigma: f64, nex: f64) -> Result<Vec<T>>
where
    T: FftReal + Real + PlaneElem,
    Complex<T>: Magnitude<R = T> + PlaneElem,
{
    let sh = a.shape();
    let k = a.view::<Complex<T>>()?;
    let rss = super::super::coils::kspace::image_rss(k, [sh[0], sh[1], sh[2], 1], 1, 1)?;
    let (s, n) = (<T as Real>::from_f64(sigma), <T as Real>::from_f64(nex));
    Ok(rss.into_iter().map(|v| v / s / n).collect())
}

fn build<T>(i: usize, e: &Entry, held: &[Array<'static>], o: &Triplet, key: &Key) -> Result<Item>
where
    T: FftReal + Real + PlaneElem,
    Complex<T>: Magnitude<R = T> + PlaneElem,
{
    let (sigma, nex) = (floats(e, "sigma_root")?, floats(e, "nex_root")?);
    let sh = held[0].shape();
    let (h, w) = (sh[1], sh[2]);
    let mut stack: Vec<T> = Vec::with_capacity(3 * h * w);
    for (j, a) in held.iter().enumerate() {
        if a.shape()[1..] != sh[1..] {
            return Err(Error::Value(format!(
                "M4Raw triplet entry {}: series of in-plane shapes {:?} and {:?}",
                e.path,
                &sh[1..],
                &a.shape()[1..]
            )));
        }
        stack.extend(series::<T>(a, sigma[j], nex[j])?);
    }
    let (views, plan) = (&o.views, &o.plan);
    let x = as_float(Array::owned(&[3, h, w, 1], stack)?, plan)?;
    let mut slots = vec![
        ("input".to_owned(), image_slot(x.clone())?),
        ("target".to_owned(), image_slot(x.clone())?),
    ];
    let mut order = vec!["input".to_owned(), "target".to_owned()];
    stamp(&mut slots, &mut order, &e.meta);
    let pair = match views {
        Views::None => None,
        Views::Fixed(ids) => Some(((i % 3, (i % 3 + 1) % 3), ids)),
        Views::Drawn(ids) => Some((drawn_pair(key, i, OP_VIEWS, 3)?, ids)),
    };
    if let Some(((a, b), ids)) = pair {
        let view = |c: usize| -> Result<Slot<'static>> {
            let data = x.bytes();
            let n = data.len() / 3;
            let mut v = Array::zeros_of(x.dtype(), &[1, h, w])?;
            v.bytes_mut()?.copy_from_slice(&data[c * n..(c + 1) * n]);
            Ok(Slot::Array {
                data: v,
                bool: false,
            })
        };
        let added = [
            ("view_a".to_owned(), view(a)?),
            ("view_b".to_owned(), view(b)?),
            ("contrast_idx_a".to_owned(), Slot::Meta(Meta::Int(ids[a]))),
            ("contrast_idx_b".to_owned(), Slot::Meta(Meta::Int(ids[b]))),
        ];
        insert_before(&mut slots, &mut order, "subject_index", added);
    }
    Ok(Item {
        subject: Subject::new(slots)?,
        links: Vec::new(),
        order,
        plain: vec!["slice_index".into()],
        notes: Vec::new(),
    })
}

/// `M4RawTripletDataset`: its views and the precision plan.
pub struct Triplet {
    views: Views,
    plan: PrecisionPlan,
}

impl Family for Triplet {
    fn parse(o: &Options<'_>) -> Result<Self> {
        let plan = o.precision()?;
        let views = match o.text("views")? {
            "none" => Views::None,
            mode => {
                let ids = o.ints("contrast_ids")?;
                let ids: [i64; 3] = ids.try_into().map_err(|v: Vec<i64>| {
                    Error::Value(format!("M4Raw triplet contrast_ids {v:?}: three ids"))
                })?;
                match mode {
                    "fixed" => Views::Fixed(ids),
                    "drawn" => Views::Drawn(ids),
                    m => {
                        return Err(Error::Value(format!(
                            "M4Raw triplet views={m:?}: 'none', 'fixed' or 'drawn'"
                        )));
                    }
                }
            }
        };
        Ok(Triplet { views, plan })
    }

    fn draws(&self) -> bool {
        matches!(self.views, Views::Drawn(_))
    }

    fn item(&self, i: usize, e: &Entry, key: &Key) -> Result<Item> {
        let paths: Vec<&str> = e
            .links
            .iter()
            .filter(|(r, _)| r == "series")
            .map(|(_, p)| p.as_str())
            .collect();
        if paths.len() != 3 {
            return Err(Error::Value(format!(
                "M4Raw triplet entry {}: {} series linked, not 3",
                e.path,
                paths.len()
            )));
        }
        let held = paths
            .iter()
            .map(|p| held_slice(p, e.slice, &self.plan))
            .collect::<Result<Vec<_>>>()?;
        by_complex!(held[0].dtype(), "M4Raw triplet held as", |T| build::<T>(
            i, e, &held, self, key
        ))
    }
}
