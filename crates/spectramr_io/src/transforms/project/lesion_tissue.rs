//! The tissue and sequence inputs of `SyntheticLesionTransform` (`data/transforms/synthetic_lesion.py`):
//! the crude `(rho, T1, T2)` of `_crude_tissue_params` (intensity tertiles inside the brain mask,
//! or above the mean) and the acquisition metadata the owner hands `MultiPhysicsBlochLayer`.
//!
//! Divergences from the owner, each raised by name rather than defaulted: a non-numeric TR/TE/TI/
//! b_value (the owner's `_get_param` substitutes its default), and an unknown `contrast_type`
//! string (the owner's transform map substitutes spin echo). The tertile quantiles are
//! `kernels::select::quantile_torch` with no decimation, i.e. torch's linear quantile.

use super::super::super::core::error::{Error, Result};
use super::super::super::kernels::bloch::{Contrast, Seq};
use super::super::super::kernels::select::quantile::quantile_torch;
use super::super::super::sample::subject::Meta;

/// `(rho, T1 ms, T2 ms)` of the owner's `_TISSUE_TABLE_3T`.
pub(crate) const WM: (f32, f32, f32) = (0.65, 832.0, 79.6);
pub(crate) const GM: (f32, f32, f32) = (0.78, 1331.0, 110.0);
const CSF: (f32, f32, f32) = (1.0, 4000.0, 2000.0);
const BACKGROUND: (f32, f32, f32) = (0.0, 1.0, 1.0);

/// The owner's flip angle default (`multi_physics_bloch.py`, 10 degrees) plus its `1e-6`.
const FLIP_DEG: f64 = 10.0;

pub struct Tissue {
    pub rho: Vec<f32>,
    pub t1: Vec<f32>,
    pub t2: Vec<f32>,
}

/// `_crude_tissue_params(image, brain_mask)`: `mask` is the channel-0 brain mask, `None` when the
/// subject has no `brain_mask` (then the voxels above the mean are "inside").
pub fn crude(mag: &[f32], mask: Option<&[f32]>) -> Result<Tissue> {
    let n = mag.len();
    let inside: Vec<bool> = match mask {
        Some(m) => {
            if m.len() != n {
                return Err(Error::Value(format!(
                    "brain_mask has {} voxels, the image {n}",
                    m.len()
                )));
            }
            m.iter().map(|&v| v > 0.5).collect()
        }
        None => {
            let mean = mag.iter().map(|&v| f64::from(v)).sum::<f64>() / n as f64;
            mag.iter().map(|&v| f64::from(v) > mean).collect()
        }
    };
    let vals: Vec<f32> = mag
        .iter()
        .zip(&inside)
        .filter(|(_, i)| **i)
        .map(|(&v, _)| v)
        .collect();
    let mut t = Tissue {
        rho: vec![BACKGROUND.0; n],
        t1: vec![BACKGROUND.1; n],
        t2: vec![BACKGROUND.2; n],
    };
    if vals.is_empty() {
        return Ok(t);
    }
    let m = vals.len();
    let mut scratch = vec![0f32; m];
    let q1 = quantile_torch(&vals, 0.33, m, &mut scratch)?;
    let q2 = quantile_torch(&vals, 0.66, m, &mut scratch)?;
    for i in 0..n {
        if !inside[i] {
            continue;
        }
        let v = mag[i];
        let c = if v <= q1 {
            WM
        } else if v <= q2 {
            GM
        } else {
            CSF
        };
        t.rho[i] = c.0;
        t.t1[i] = c.1;
        t.t2[i] = c.2;
    }
    Ok(t)
}

fn number(pairs: &[(String, Meta)], key: &str, default: f64) -> Result<f32> {
    match pairs.iter().find(|(k, _)| k == key).map(|(_, v)| v) {
        None => Ok(default as f32),
        Some(Meta::Float(f)) => Ok(*f as f32),
        Some(Meta::Int(i)) => Ok(*i as f32),
        Some(other) => Err(Error::Type(format!(
            "acquisition_params[{key:?}] must be a number for the Bloch synthesis, got {other:?}"
        ))),
    }
}

/// The owner's `(contrast, sequence)` for `acquisition_params` (`None`: the transform's default
/// spin-echo metadata, TE 15, TR 2000, TI 0). The owner's Bloch defaults (TR 2 ms, TE 0.01 ms,
/// TI 0) apply to keys a dict omits, as in the owner.
pub fn sequence(acq: Option<&Meta>) -> Result<(Contrast, Seq)> {
    let (pairs, ct): (Vec<(String, Meta)>, Option<Meta>) = match acq {
        None | Some(Meta::None) => (
            vec![
                ("TE".into(), Meta::Float(15.0)),
                ("TR".into(), Meta::Float(2000.0)),
                ("TI".into(), Meta::Float(0.0)),
            ],
            Some(Meta::Str("spin_echo".into())),
        ),
        Some(Meta::Map(p)) => {
            let ct = p
                .iter()
                .find(|(k, _)| k == "contrast_type")
                .map(|(_, v)| v.clone());
            (p.clone(), ct)
        }
        Some(other) => {
            return Err(Error::Type(format!(
                "acquisition_params must be a mapping, got {other:?}"
            )));
        }
    };
    let (tr, te, ti) = (
        number(&pairs, "TR", 2.0)?,
        number(&pairs, "TE", 0.01)?,
        number(&pairs, "TI", 0.0)?,
    );
    let contrast = match ct {
        Some(Meta::Str(name)) => Contrast::from_name(&name)?,
        Some(Meta::Int(code)) => Contrast::from_code(code)?,
        _ => Contrast::infer(ti, te),
    };
    let seq = Seq {
        tr_ms: tr,
        te_ms: te,
        ti_ms: ti,
        alpha: (FLIP_DEG.to_radians() as f32) + 1e-6,
        b_value: number(&pairs, "b_value", 0.0)?,
        adc: 0.8e-3,
    };
    Ok((contrast, seq))
}
