//! The flip-angle response to a B1+ scale map, one native owner of `catalogue/transmit_signal.py`
//! (shared by D51 `b1_transmit` and D52 `dielectric_b1`): the signal ratio `S(κ) / S(1)` by
//! sequence ([`Signal`]), the prescan calibration of a map ([`calibrated_kappa`]) and `x` times the
//! ratio ([`apply_ratio`], torch's `x * r`: complex times `(r, 0)`, a real `x` keeping its sign).
//!
//! Every step in the owner's float32 order (a Python scalar is a float32 factor; `1 / t1` is
//! torch's `reciprocal` then a multiply, as `Tensor.__rtruediv__`); `sin`, `cos`, `exp` are libm
//! against SLEEF. The support mean is a float64 sum against torch's float32 cascade.

use super::super::core::error::{Error, Result};
use super::kspace::{Mul, Per, scale};
use super::{Ctx, DataMut, Opt};

const MODELS: &str = "['gre', 'spin_echo', 'spoiled_gre', 'tse']";
const MAX_GRE_FA_DEG: f64 = 120.0;

/// A sequence's transmit model with its float32 constants.
pub(super) enum Signal {
    /// `sin(κ 90°) sin²(κ 180° / 2)`.
    SpinEcho,
    /// `sin(κ α) / sin α`, or with a TR the Ernst ratio; `e1 = exp(-TR / T1)`.
    Gre {
        alpha: f32,
        sin_a: f32,
        e1: Option<(f32, f32)>,
    },
}

fn py(v: f64) -> String {
    Opt::Num(v).py_repr()
}

impl Signal {
    /// `check_signal_args` on the options `sequence`, `fa_deg`, `tr_ms`, `t1_ms`.
    pub(super) fn from_ctx(ctx: &Ctx) -> Result<Self> {
        let seq = match ctx.find("sequence") {
            Some(Opt::Null) => "None",
            _ => ctx.opt_str("sequence", "spin_echo")?,
        };
        let (fa, tr) = (ctx.opt_nullable("fa_deg")?, ctx.opt_nullable("tr_ms")?);
        let t1 = ctx.opt("t1_ms", 1000.0)?;
        let gre = match seq {
            "gre" | "spoiled_gre" => true,
            "spin_echo" | "tse" => false,
            _ => {
                return Err(Error::Value(format!(
                    "no transmit signal model for sequence '{seq}'; modelled: {MODELS}"
                )));
            }
        };
        let none = |v: Option<f64>| v.map_or("None".to_owned(), py);
        if gre {
            let Some(fa) = fa else {
                return Err(Error::Value(format!(
                    "the '{seq}' transmit model needs fa_deg (no default)"
                )));
            };
            if !(0.0 < fa && fa < MAX_GRE_FA_DEG) {
                return Err(Error::Value(format!(
                    "fa_deg must be in (0, {MAX_GRE_FA_DEG:.1}) so that kappa * fa stays below 180 \
                     degrees for kappa <= 1.5, got {}",
                    py(fa)
                )));
            }
        } else if fa.is_some() || tr.is_some() {
            return Err(Error::Value(format!(
                "fa_deg and tr_ms are not modelled by this axis for sequence '{seq}'; fa_deg={}, \
                 tr_ms={} would be ignored",
                none(fa),
                none(tr)
            )));
        }
        if let Some(tr) = tr
            && (tr.is_nan() || tr <= 0.0)
        {
            return Err(Error::Value(format!(
                "tr_ms must be positive, got {}",
                py(tr)
            )));
        }
        if t1.is_nan() || t1 <= 0.0 {
            return Err(Error::Value(format!(
                "t1_ms must be positive, got {}",
                py(t1)
            )));
        }
        let Some(fa) = fa.filter(|_| gre) else {
            return Ok(Signal::SpinEcho);
        };
        let a = fa.to_radians();
        let e1 = tr.map(|tr| {
            let e1 = ((1.0 / t1 as f32) * (-tr) as f32).exp();
            (e1, 1.0 - e1 * a.cos() as f32)
        });
        Ok(Signal::Gre {
            alpha: a as f32,
            sin_a: a.sin() as f32,
            e1,
        })
    }

    /// `S(κ) / S(1)`.
    pub(super) fn ratio(&self, k: f32) -> f32 {
        match *self {
            Signal::SpinEcho => {
                let exc = (k * std::f64::consts::FRAC_PI_2 as f32).sin();
                let r = ((k * std::f64::consts::PI as f32) / 2.0).sin();
                exc * (r * r)
            }
            Signal::Gre {
                alpha,
                sin_a,
                e1: None,
            } => (alpha * k).sin() / sin_a,
            Signal::Gre {
                alpha,
                sin_a,
                e1: Some((e1, norm)),
            } => {
                let ernst = (alpha * k).sin() / (1.0 - e1 * (alpha * k).cos());
                ernst * norm / sin_a
            }
        }
    }
}

/// `calibrated_kappa`: per sample (`n` pixels each of `full` and its 0/1 `support`), `1 + θ (full
/// / <full>_support - 1)` inside the support, 1 outside; an empty support divides by 1.
pub(super) fn calibrated_kappa(full: &[f32], support: &[f32], n: usize, theta: f32) -> Vec<f32> {
    let mut kappa = Vec::with_capacity(support.len());
    for (s, sup) in support.chunks(n).enumerate() {
        let f = &full[(s * n) % full.len()..][..n];
        let sum: f64 = f.iter().zip(sup).map(|(&a, &w)| f64::from(a * w)).sum();
        let count = sup.iter().map(|&w| f64::from(w)).sum::<f64>() as f32;
        let mean = sum as f32 / count.max(1.0);
        kappa.extend(f.iter().zip(sup).map(|(&a, &w)| {
            let d = if w > 0.0 { a / mean - 1.0 } else { 0.0 };
            1.0 + theta * d
        }));
    }
    kappa
}

/// `x *= ratio`, the ratio per `(sample, pixel)` or, `per_coil`, per `(sample, coil, pixel)`.
pub(super) fn apply_ratio(ctx: &Ctx, out: DataMut, ratio: &[f32], per_coil: bool) -> Result<()> {
    let [b, c, h, w] = ctx.shape;
    let n = h * w;
    let at = |i: usize| {
        if per_coil {
            i
        } else {
            (i / (c * n)) * n + i % n
        }
    };
    match out {
        DataMut::Complex(z) => {
            let shape = if per_coil {
                [b * c, 1, h, w]
            } else {
                ctx.shape
            };
            scale(z, shape, Mul::Real(ratio), Per::Point, ctx.threads)
        }
        DataMut::Real(x) => {
            x.iter_mut()
                .enumerate()
                .for_each(|(i, v)| *v *= ratio[at(i)]);
            Ok(())
        }
    }
}
