//! `CoilSubset` and `CoilDropout` (`data/transforms/coil_subset.py`): zero the dropped coils of
//! every coil-carrying image, renormalise the maps to unit coil-RSS, mask the noise covariance
//! and publish `coil_keep`, all through `coils/` (`subset_keep`, `dropout_keep_stream`,
//! `zero_coils_threads` with the owner's multiply rule, `unit_coil_rss_threads`,
//! `mask_covariance`) and `sample::cast::magnitude`.
//!
//! Order and refusals are the owner's: the served count (`input`: complex channels, else
//! interleaved pairs) is checked first, then a whitened subject and a second subset are refused.
//! `CoilDropout` draws its keep set from one stream (`"CoilDropout"`; distribution-only against
//! torch's global RNG); a replayed `keep` replaces that one draw with a recorded keep set (bitwise
//! parity). Both are built from their shells' `_plane_options` (`coils_spec`). `full`
//! reference copies `target` before the masking and adds it as `target_full_coil` (a sync).
//! Coil data must be float32/64 or complex64/128 (the owner would multiply any dtype).
//! Peak memory: one output per coil image, maps and covariance.

use super::super::super::coils::apply::{CoilElem, ZeroRule, mask_covariance, zero_coils_threads};
use super::super::super::coils::combine::unit_coil_rss_threads;
use super::super::super::coils::dropout::{check_served, dropout_keep_stream, subset_keep};
use super::super::super::core::dtype::DType;
use super::super::super::core::error::{Error, Result};
use super::super::super::kernels::math::Real;
use super::super::super::sample::array::Array;
use super::super::super::sample::cast;
use super::super::super::sample::pyrepr;
use super::super::super::sample::subject::{Entry, Subject};
use super::super::stage::{Drawn, ItemDesc, Planned, Stage, StageCtx, put};
use num_complex::Complex;

pub const COIL_KEEP_KEY: &str = "coil_keep";
pub const FULL_COIL_REFERENCE_KEY: &str = "target_full_coil";
pub(crate) const MAPS: &str = "sensitivity_complex";
pub(crate) const MAGNITUDE_MAPS: &str = "sensitivity";
pub(crate) const NOISE: &str = "noise_covariance";
pub(crate) const WHITENED: [&str; 2] = ["coil_whitening_record", "coil_unwhitener"];

pub enum Rule {
    Subset(Vec<usize>),
    Dropout { probability: f64, min_coils: usize },
}

pub struct CoilKeep {
    pub rule: Rule,
    pub full_reference: bool,
    /// `NON_COIL_KEYS`: images that pass through untouched.
    pub non_coil: Vec<String>,
}

/// The dropout's stream, and the op its replayed `keep` is injected under.
pub const DROPOUT: &str = "CoilDropout";

/// `served_coils`: complex channels of `input`, or its interleaved pairs.
fn served(s: &Subject<'_>) -> Result<usize> {
    let d = s.image("input")?.data();
    let c = d.shape().first().copied().unwrap_or(0);
    Ok(if d.dtype().is_complex() { c } else { c / 2 })
}

impl Stage for CoilKeep {
    fn planned(&self) -> Planned {
        match self.rule {
            Rule::Subset(_) => Planned::Batch,
            Rule::Dropout { .. } => Planned::Draws,
        }
    }

    fn draw(&self, _item: &ItemDesc<'_>, ctx: &mut StageCtx) -> Result<Drawn> {
        Ok(Drawn::Seed(ctx.seed(DROPOUT)?))
    }

    fn apply(&self, s: &mut Subject<'_>, ctx: &mut StageCtx) -> Result<()> {
        let coils = served(s)?;
        let mut keep = vec![false; coils];
        match &self.rule {
            Rule::Subset(indices) => subset_keep(indices, &mut keep)?,
            Rule::Dropout {
                probability,
                min_coils,
            } => match ctx.replayed_as::<Vec<bool>>(DROPOUT, "keep", 1)? {
                Some(given) => {
                    check_served(*min_coils, coils)?;
                    if given.len() != coils {
                        return Err(Error::Value(format!(
                            "a given keep set of {} coils for {coils} served coils",
                            given.len()
                        )));
                    }
                    keep = given;
                }
                None => {
                    let stream = ctx.stream(DROPOUT)?;
                    dropout_keep_stream(&stream, 0, *probability, *min_coils, &mut keep)?;
                }
            },
        }
        self.keep_coils(s, &keep, ctx.threads)
    }
}

impl CoilKeep {
    fn keep_coils(&self, s: &mut Subject<'_>, keep: &[bool], threads: usize) -> Result<()> {
        if WHITENED.iter().any(|k| s.contains(k)) {
            return Err(Error::Value(
                "coil subset ran after coil_whitening; the whitener of the kept coils is derived \
                 from Sigma_KK, so the subset must precede it."
                    .into(),
            ));
        }
        if s.contains(COIL_KEEP_KEY) {
            return Err(Error::Value(format!(
                "'{COIL_KEEP_KEY}' is already set; two coil subsets in one chain."
            )));
        }
        let reference = match (self.full_reference, s.get("target")) {
            (true, Some(Entry::Image(t))) => {
                let mut copy = t.clone();
                copy.replace_data(t.data().clone().into_owned())?;
                Some(copy)
            }
            _ => None,
        };
        if !keep.iter().all(|&k| k) {
            let names: Vec<String> = (s.images(false).iter())
                .map(|(n, _)| n.to_string())
                .filter(|n| !self.non_coil.contains(n) && n != MAPS && n != MAGNITUDE_MAPS)
                .collect();
            for name in names {
                let out = masked(s.image(&name)?.data(), keep, &name, threads)?;
                put(s, &name, out)?;
            }
            let maps = [MAPS, MAGNITUDE_MAPS].into_iter().find(|k| s.contains(k));
            if let Some(key) = maps {
                let unit = unit_rss(&masked(s.image(key)?.data(), keep, key, threads)?, threads)?;
                set_coil_maps(s, key, unit, threads)?;
            }
            if let Some((cov, false)) = s.array(NOISE) {
                let out = covariance(cov, keep)?;
                s.insert_array(NOISE, out, false);
            }
        }
        let bytes = keep.iter().map(|&k| k as u8).collect();
        s.insert_array(
            COIL_KEEP_KEY,
            Array::owned::<u8>(&[keep.len()], bytes)?,
            true,
        );
        if let Some(r) = reference {
            s.insert(FULL_COIL_REFERENCE_KEY.into(), Entry::Image(r));
            s.request_sync();
        }
        Ok(())
    }
}

/// `set_coil_maps`: `unit` under `key`; with `key` the complex maps, `sensitivity` follows in the
/// representation it arrived in (complex, else the modulus).
pub(super) fn set_coil_maps(
    s: &mut Subject<'_>,
    key: &str,
    unit: Array<'static>,
    threads: usize,
) -> Result<()> {
    let magnitude = (key == MAPS && s.contains(MAGNITUDE_MAPS))
        .then(|| {
            s.image(MAGNITUDE_MAPS)
                .map(|m| m.data().dtype().is_complex())
        })
        .transpose()?;
    match magnitude {
        Some(true) => put(s, MAGNITUDE_MAPS, unit.clone())?,
        Some(false) => {
            if !unit.dtype().is_complex() {
                return Err(Error::Type(format!(
                    "maps must be complex, not {}",
                    unit.dtype().name()
                )));
            }
            put(s, MAGNITUDE_MAPS, cast::magnitude(&unit, threads)?)?
        }
        None => {}
    }
    put(s, key, unit)
}

/// `x` (one of the four float dtypes) as `$T`, through `$f`.
macro_rules! by_float {
    ($x:expr, $what:expr, |$T:ident| $body:expr) => {
        match $x.dtype() {
            DType::F32 => {
                type $T = f32;
                $body
            }
            DType::F64 => {
                type $T = f64;
                $body
            }
            DType::C64 => {
                type $T = Complex<f32>;
                $body
            }
            DType::C128 => {
                type $T = Complex<f64>;
                $body
            }
            d => Err(Error::Type(format!(
                "{} must be float or complex, not {}",
                $what,
                d.name()
            ))),
        }
    };
}

/// `_masked`: `x * keep` per coil, `per_coil` channels each, with the owner's shape check.
fn masked(x: &Array<'_>, keep: &[bool], name: &str, threads: usize) -> Result<Array<'static>> {
    let per_coil = if x.dtype().is_complex() || name == MAGNITUDE_MAPS {
        1
    } else {
        2
    };
    let sh = x.shape();
    if sh.len() != 4 || sh[0] != per_coil * keep.len() {
        let shown: Vec<f64> = sh.iter().map(|&d| d as f64).collect();
        return Err(Error::Value(format!(
            "coil subset cannot mask '{name}': shape {} is not {} coils ({} channels). Name it \
             in NON_COIL_KEYS if it is not coil data.",
            pyrepr::tuple(&shown, true),
            keep.len(),
            per_coil * keep.len()
        )));
    }
    let drop: Vec<bool> = keep.iter().map(|&k| !k).collect();
    let post = sh[1] * sh[2] * sh[3];
    by_float!(x, name, |T| {
        let mut out = vec![<T as CoilElem>::ZERO; x.len()];
        let shape = (1, keep.len(), post);
        let rule = ZeroRule::Multiply;
        zero_coils_threads(
            Some(x.view::<T>()?),
            shape,
            per_coil,
            &drop,
            None,
            rule,
            &mut out,
            threads,
        )?;
        Array::owned(sh, out)
    })
}

/// `unit_coil_rss(maps, coil_dim=0)` (eps 1e-8 in the maps' real dtype).
pub(super) fn unit_rss(maps: &Array<'_>, threads: usize) -> Result<Array<'static>> {
    let sh = maps.shape();
    let shape = (1, sh[0], sh[1..].iter().product());
    by_float!(maps, "maps", |T| {
        let mut out = vec![<T as CoilElem>::ZERO; maps.len()];
        let eps = Real::from_f64(1e-8);
        unit_coil_rss_threads(maps.view::<T>()?, shape, eps, &mut out, threads)?;
        crate::kernels::math::canon::canonical_nan(&mut out);
        Array::owned(sh, out)
    })
}

/// `cov * (keep[:, None] & keep[None, :])`.
fn covariance(cov: &Array<'_>, keep: &[bool]) -> Result<Array<'static>> {
    by_float!(cov, "noise_covariance", |T| {
        let mut out = vec![<T as CoilElem>::ZERO; cov.len()];
        mask_covariance(cov.view::<T>()?, keep, &mut out)?;
        Array::owned(cov.shape(), out)
    })
}
