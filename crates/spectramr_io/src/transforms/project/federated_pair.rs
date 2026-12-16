//! `FederatedPair`: the cross-contrast pair of M4Raw (`_load_item` after its single-contrast
//! branch) assembled from the two sides' `p_input` and `p_target` `(S, C, H, W)` that
//! `RepetitionTarget` wrote, under `layout` (`source_layout`):
//!
//! - `stacked`: the source's coil channels before the target's in `input` and `target`
//!   (`torch.cat` on the coil axis); `federated_target_channel_start` is 1 under
//!   `stacked_combine: per_contrast`, else the served channels' half (2 when the coil head combines,
//!   else every coil); when it combines, the source's coil count as the private `split` stamp.
//! - `separate`: the target side's `input` and `target`, the source's input as `kspace_source`;
//!   `target_only`: the target side's alone.
//!
//! Whether the coil head combines is the source's private bool `combine` (read, left for the
//! layout). The keys come out complex `(S, C, H, W)` images. A pair that is absent passes; a layout
//! missing for a served pair raises. Equivalence: bitwise the family's pair before M8d-3. Peak
//! memory: both sides' tensors and the two concatenations.

use super::super::super::core::dtype::DType;
use super::super::super::core::error::{Error, Result};
use super::super::super::core::refusal::{Class, Refusal};
use super::super::super::sample::args::{Args, Opt, Spec, Ty};
use super::super::super::sample::array::PlaneElem;
use super::super::super::sample::repetition::{INPUT, TARGET, key};
use super::super::super::sample::subject::{Entry, Meta, Subject};
use super::super::super::sample::{Array, Domain, Image, Kind};
use super::super::stage::concat_role::private;
use super::super::stage::{Stage, StageCtx, StageSpec};
use num_complex::Complex;

const STAGE: &str = "FederatedPair";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Layout {
    Stacked { per_contrast: bool },
    Separate,
    TargetOnly,
}

pub struct FederatedPair {
    layout: Option<Layout>,
    /// The source's and the target's group prefixes.
    sides: [String; 2],
    combine: String,
    split: String,
}

fn refused(t: String) -> Refusal {
    Refusal::owner(Class::Value, t)
}

fn private_text(a: &Args<'_>, k: &'static str) -> std::result::Result<String, Refusal> {
    let v = a.text(k)?.to_owned();
    if !private(&v) {
        return Err(refused(format!(
            "{STAGE} {k} {v:?} must be a private key (a leading underscore)"
        )));
    }
    Ok(v)
}

impl StageSpec for FederatedPair {
    const SPEC: Spec = Spec {
        name: STAGE,
        options: &[
            Opt::optional("layout", Ty::Text),
            Opt::optional("stacked_combine", Ty::Text),
            Opt::required("sides", Ty::Texts),
            Opt::required("combine", Ty::Text),
            Opt::required("split", Ty::Text),
        ],
    };

    fn build(a: &Args<'_>) -> std::result::Result<Self, Refusal> {
        let per_contrast = match a.optional("stacked_combine")? {
            None => false,
            Some(Meta::Str(t)) if t == "per_contrast" => true,
            Some(_) => return Err(a.wrong_value("stacked_combine")),
        };
        let layout = match a.optional("layout")? {
            None => None,
            Some(Meta::Str(t)) => Some(match t.as_str() {
                "stacked" => Layout::Stacked { per_contrast },
                "separate" => Layout::Separate,
                "target_only" => Layout::TargetOnly,
                _ => return Err(a.wrong_value("layout")),
            }),
            Some(_) => return Err(a.wrong_value("layout")),
        };
        if per_contrast && !matches!(layout, Some(Layout::Stacked { .. })) {
            return Err(refused(format!(
                "{STAGE} stacked_combine is the 'stacked' layout's"
            )));
        }
        let sides: Vec<&str> = a.texts("sides")?;
        let [src, tgt] = sides[..] else {
            return Err(refused(format!(
                "{STAGE} sides are two group prefixes, source then target"
            )));
        };
        if !private(src) || !private(tgt) || src == tgt {
            return Err(refused(format!(
                "{STAGE} sides must be two private prefixes, got {sides:?}"
            )));
        }
        Ok(FederatedPair {
            layout,
            sides: [src.to_owned(), tgt.to_owned()],
            combine: private_text(a, "combine")?,
            split: private_text(a, "split")?,
        })
    }
}

/// `(S, C_a, H, W)` and `(S, C_b, H, W)` concatenated on the coil axis (`torch.cat(dim=1)`).
impl FederatedPair {
    /// `(layout, sides, combine, split)` (the device description's reading).
    pub fn parts(&self) -> (Option<Layout>, &[String; 2], &str, &str) {
        (self.layout, &self.sides, &self.combine, &self.split)
    }
}

fn coil_cat<T: Copy>(a: &[T], b: &[T], [s, ca, h, w]: [usize; 4], cb: usize) -> Vec<T> {
    let (na, nb) = (ca * h * w, cb * h * w);
    let mut out = Vec::with_capacity(a.len() + b.len());
    for sl in 0..s {
        out.extend_from_slice(&a[sl * na..(sl + 1) * na]);
        out.extend_from_slice(&b[sl * nb..(sl + 1) * nb]);
    }
    out
}

fn cat_as<T>(a: &Array<'_>, b: &Array<'_>, sa: [usize; 4], cb: usize) -> Result<Array<'static>>
where
    Complex<T>: PlaneElem + Copy,
{
    let v = coil_cat(a.view::<Complex<T>>()?, b.view::<Complex<T>>()?, sa, cb);
    Array::owned(&[sa[0], sa[1] + cb, sa[2], sa[3]], v)
}

fn cat(a: &Array<'_>, b: &Array<'_>, sa: [usize; 4], cb: usize) -> Result<Array<'static>> {
    match a.dtype() {
        DType::C64 => cat_as::<f32>(a, b, sa, cb),
        _ => cat_as::<f64>(a, b, sa, cb),
    }
}

fn take(s: &mut Subject<'_>, k: &str) -> Result<Array<'static>> {
    match s.remove(k) {
        Ok(Entry::Image(im)) => Ok(im.into_data().into_owned()),
        _ => Err(Error::Value(format!(
            "{STAGE}: {k:?} must be a served image"
        ))),
    }
}

fn shape4(a: &Array<'_>, k: &str) -> Result<[usize; 4]> {
    match a.shape() {
        &[s, c, h, w] => Ok([s, c, h, w]),
        sh => Err(Error::Value(format!(
            "{STAGE}: {k:?} must be (S, C, H, W), got {sh:?}"
        ))),
    }
}

fn put(s: &mut Subject<'_>, k: &str, a: Array<'static>) -> Result<()> {
    s.insert(
        k.to_owned(),
        Entry::Image(Image::new(a, None, Kind::Scalar, Domain::Image)?),
    );
    Ok(())
}

impl Stage for FederatedPair {
    fn apply(&self, s: &mut Subject<'_>, _ctx: &mut StageCtx) -> Result<()> {
        let [src, tgt] = &self.sides;
        let keys = [
            key(src, INPUT),
            key(src, TARGET),
            key(tgt, INPUT),
            key(tgt, TARGET),
        ];
        if !keys.iter().any(|k| s.contains(k)) {
            return Ok(());
        }
        let Some(layout) = self.layout else {
            return Err(Error::Value(format!(
                "{STAGE}: a pair was served and no layout was given"
            )));
        };
        let combine = match s.get(&self.combine) {
            Some(Entry::Meta(Meta::Bool(b))) => *b,
            _ => {
                return Err(Error::Value(format!(
                    "{STAGE}: {:?} must be a bool stamp",
                    self.combine
                )));
            }
        };
        if !keys.iter().all(|k| s.contains(k)) {
            return Err(Error::Value(format!(
                "{STAGE}: a pair needs all of {keys:?}"
            )));
        }
        // Each public key lands before the last private image leaves: a subject keeps one image.
        let (src_in, src_t) = (take(s, &keys[0])?, take(s, &keys[1])?);
        let (ss, ts) = (
            shape4(&src_in, &keys[0])?,
            shape4(s.image(&keys[2])?.data(), &keys[2])?,
        );
        match layout {
            Layout::Stacked { per_contrast } => {
                if (ss[0], ss[2], ss[3]) != (ts[0], ts[2], ts[3]) {
                    return Err(Error::Runtime(format!(
                        "Sizes of tensors must match except in dimension 1: the source k-space is \
                         {ss:?} and the target {ts:?} (S, C, H, W)"
                    )));
                }
                let tgt_in = take(s, &keys[2])?;
                put(s, "input", cat(&src_in, &tgt_in, ss, ts[1])?)?;
                let tgt_t = take(s, &keys[3])?;
                put(s, "target", cat(&src_t, &tgt_t, ss, ts[1])?)?;
                let channels = if combine { 2 } else { (ss[1] + ts[1]) as i64 };
                let start = if per_contrast { 1 } else { channels };
                s.insert(
                    "federated_target_channel_start".into(),
                    Entry::Meta(Meta::Int(start)),
                );
                if combine {
                    s.insert(self.split.clone(), Entry::Meta(Meta::Int(ss[1] as i64)));
                }
            }
            Layout::Separate | Layout::TargetOnly => {
                let tgt_in = take(s, &keys[2])?;
                put(s, "input", tgt_in)?;
                let tgt_t = take(s, &keys[3])?;
                put(s, "target", tgt_t)?;
                if layout == Layout::Separate {
                    put(s, "kspace_source", src_in)?;
                }
            }
        }
        Ok(())
    }
}
