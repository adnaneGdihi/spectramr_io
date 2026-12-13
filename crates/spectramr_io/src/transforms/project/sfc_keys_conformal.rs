//! The `conformal_jacobian` producer of `SfcKeys`: `J = |Phi'(z)|` of a declared analytic map from
//! the k-space sampling region to the unit disk, at every sample of the reference's `H x W` grid.
//!
//! - Maps are `gan_mri`'s `conformal_geometry.py`: `radial` is `radial_riemann_map` (`z / radius`,
//!   `|Phi'| = 1 / radius`), `mobius` is `disk_to_disk` (`e^(i theta) (z - a) / (1 - conj(a) z)`,
//!   `|Phi'| = (1 - |a|^2) / |1 - conj(a) z|^2`; `theta` does not enter `|Phi'|`).
//! - Normalisation: sample `(i, j)` is `z = (x_j + i y_i) / sqrt 2` with `x` a `torch.linspace(-1, 1, W)`
//!   and `y` a `torch.linspace(-1, 1, H)`, the axes of `cortex_flatten_grid`, so the whole k-space
//!   square lies in the closed unit disk (corners at `|z| = 1`) and a Möbius pole `1 / conj(a)`, at
//!   `|z| > 1`, never lands on a sample; a non-finite `J` still raises as a guard.
//! - Bounds: `J >= dc_alpha / 2` everywhere, else the data-consistency step `alpha / J` would
//!   amplify the residual; a produced `J` that is not finite raises too.
//!
//! Evaluated in float64 on the host and rounded once to the reference's real dtype; a CUDA reference
//! gets the tensor moved to its device by the binding. Peak memory: `B * H * W` elements.

use super::super::super::core::dtype::DType;
use super::super::super::core::error::{Error, Result};
use super::super::super::core::refusal::{Class, Refusal};
use super::super::super::kernels::math::axis::linspace_f32;
use super::super::super::sample::args::Args;
use super::super::super::sample::array::Array;
use super::super::super::sample::subject::Meta;
use super::sfc_keys::TensorInfo;
use super::sfc_keys_values::linspace_f64;

use std::f64::consts::FRAC_1_SQRT_2;

pub const MAPS: [&str; 2] = ["radial", "mobius"];

#[derive(Clone, Debug, PartialEq)]
pub enum ConformalMap {
    Radial { radius: f64 },
    Mobius { re: f64, im: f64, theta: f64 },
}

/// The extent of `J`: `b` planes of `h x w`, float32 when `f32_out`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Plane {
    pub b: usize,
    pub h: usize,
    pub w: usize,
    pub f32_out: bool,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Conformal {
    pub map: ConformalMap,
    pub dc_alpha: f64,
}

fn bad(msg: String) -> Refusal {
    Refusal::owner(Class::Value, format!("SfcConformalFmriKeys {msg}"))
}

type Built<T> = std::result::Result<T, Refusal>;

fn number(a: &Args<'_>, k: &'static str) -> Built<Option<f64>> {
    match a.optional(k)? {
        None | Some(Meta::None) => Ok(None),
        Some(Meta::Int(i)) => Ok(Some(*i as f64)),
        Some(Meta::Float(x)) => Ok(Some(*x)),
        Some(_) => Err(a.wrong_value(k)),
    }
}

/// One axis of `z`: `torch.linspace(-1, 1, n) / sqrt 2` (the f32 linspace for an f32 reference).
pub fn disk_axis(n: usize, f32_out: bool) -> Vec<f64> {
    let line = match (n, f32_out) {
        (1, _) => vec![-1.0],
        (_, true) => linspace_f32(-1.0, 1.0, n)
            .into_iter()
            .map(f64::from)
            .collect(),
        (_, false) => linspace_f64(n),
    };
    line.into_iter().map(|v| v * FRAC_1_SQRT_2).collect()
}

impl Conformal {
    /// The producer from the six options; `None` when no map is configured. A parameter that the
    /// chosen map does not read, or a map without `conformal_jacobian`, is refused.
    pub fn build(a: &Args<'_>, jacobian: bool) -> Built<Option<Self>> {
        let name = match a.optional("conformal_map")? {
            None | Some(Meta::None) => None,
            Some(Meta::Str(s)) => Some(s.as_str()),
            Some(_) => return Err(a.wrong_value("conformal_map")),
        };
        let given = [
            ("dc_alpha", number(a, "dc_alpha")?),
            ("conformal_radius", number(a, "conformal_radius")?),
            (
                "conformal_mobius_alpha_re",
                number(a, "conformal_mobius_alpha_re")?,
            ),
            (
                "conformal_mobius_alpha_im",
                number(a, "conformal_mobius_alpha_im")?,
            ),
            (
                "conformal_mobius_theta",
                number(a, "conformal_mobius_theta")?,
            ),
        ];
        let [alpha, radius, re, im, theta] = given.map(|(_, v)| v);
        let Some(name) = name else {
            return match given.iter().find(|(_, v)| v.is_some()) {
                Some((k, _)) => Err(bad(format!("{k} needs conformal_map"))),
                None => Ok(None),
            };
        };
        if !jacobian {
            return Err(bad("conformal_map needs conformal_jacobian: true".into()));
        }
        let own = |keys: &[&str]| {
            given[1..]
                .iter()
                .find(|(k, v)| v.is_some() && !keys.contains(k))
                .map_or(Ok(()), |(k, _)| {
                    Err(bad(format!(
                        "{k} is not a parameter of conformal_map {name:?}"
                    )))
                })
        };
        let map = match name {
            "radial" => {
                own(&["conformal_radius"])?;
                let r = radius.unwrap_or(1.0);
                if !(r.is_finite() && r > 0.0) {
                    return Err(bad(format!(
                        "conformal_radius must be finite and > 0, got {r}"
                    )));
                }
                ConformalMap::Radial { radius: r }
            }
            "mobius" => {
                own(&[
                    "conformal_mobius_alpha_re",
                    "conformal_mobius_alpha_im",
                    "conformal_mobius_theta",
                ])?;
                let (re, im, theta) = (re.unwrap_or(0.0), im.unwrap_or(0.0), theta.unwrap_or(0.0));
                let modulus = re.hypot(im);
                if !modulus.is_finite() || modulus >= 1.0 || !theta.is_finite() {
                    return Err(bad(format!(
                        "mobius needs |alpha| < 1 and a finite theta, got alpha = {re} + {im}i (|alpha| = {modulus}), theta = {theta}"
                    )));
                }
                ConformalMap::Mobius { re, im, theta }
            }
            other => {
                return Err(bad(format!(
                    "conformal_map {other:?} is not one of {MAPS:?}"
                )));
            }
        };
        let dc_alpha = alpha.ok_or_else(|| bad("conformal_map needs dc_alpha".into()))?;
        if !(dc_alpha.is_finite() && dc_alpha > 0.0) {
            return Err(bad(format!(
                "dc_alpha must be finite and > 0, got {dc_alpha}"
            )));
        }
        Ok(Some(Self { map, dc_alpha }))
    }

    /// `|Phi'|` at `z = x + iy`.
    fn at(&self, x: f64, y: f64) -> f64 {
        match self.map {
            ConformalMap::Radial { radius } => 1.0 / radius,
            ConformalMap::Mobius { re, im, .. } => {
                let (p, q) = (1.0 - (re * x + im * y), re * y - im * x);
                (1.0 - re * re - im * im) / (p * p + q * q)
            }
        }
    }

    /// The shape and dtype of `J` for reference `r`: `(B, 1, H, W)` in its real dtype.
    pub fn plane(&self, r: Option<TensorInfo>) -> Result<Plane> {
        let r = r.ok_or_else(|| {
            Error::Value("conformal_jacobian from a conformal_map needs a tensor under image, input or target".into())
        })?;
        let (b, (h, w)) = match (r.lead, r.hw) {
            (Some(b), Some(hw)) => (b, hw),
            _ => {
                return Err(Error::Value(
                    "conformal_jacobian needs a reference of shape (B, ..., H, W)".into(),
                ));
            }
        };
        let f32_out = match r.dtype {
            DType::F32 | DType::C64 => true,
            DType::F64 | DType::C128 => false,
            d => {
                return Err(Error::Unsupported(format!(
                    "conformal_jacobian of a {} reference is not served",
                    d.name()
                )));
            }
        };
        Ok(Plane { b, h, w, f32_out })
    }

    /// `J` of shape `(B, 1, H, W)` in the reference's real dtype.
    pub fn jacobian(&self, p: Plane) -> Result<Array<'static>> {
        let Plane { b, h, w, f32_out } = p;
        let (xs, ys) = (disk_axis(w, f32_out), disk_axis(h, f32_out));
        let round = |v: f64| if f32_out { f64::from(v as f32) } else { v };
        let plane: Vec<f64> = ys
            .iter()
            .flat_map(|&y| xs.iter().map(move |&x| (x, y)))
            .map(|(x, y)| round(self.at(x, y)))
            .collect();
        self.check(&plane, w)?;
        if f32_out {
            let one: Vec<f32> = plane.iter().map(|&v| v as f32).collect();
            Array::owned(&[b, 1, h, w], one.repeat(b))
        } else {
            Array::owned(&[b, 1, h, w], plane.repeat(b))
        }
    }

    /// The owner's refusal for a non-finite `J` at (`row`, `column`).
    pub fn not_finite(&self, row: usize, column: usize) -> Error {
        Error::Value(format!(
            "conformal_jacobian is not finite at k-space sample (row {row}, column {column}) of {:?}",
            self.map
        ))
    }

    /// The owner's refusal for a smallest `J` below `dc_alpha / 2`.
    pub fn too_small(&self, min: f64) -> Error {
        Error::Value(format!(
            "conformal_jacobian minimum {min} is below dc_alpha / 2 = {} (dc_alpha = {}): the data-consistency step would amplify the residual",
            self.dc_alpha / 2.0,
            self.dc_alpha
        ))
    }

    fn check(&self, plane: &[f64], w: usize) -> Result<()> {
        if let Some(i) = plane.iter().position(|v| !v.is_finite()) {
            return Err(self.not_finite(i / w, i % w));
        }
        let min = plane.iter().copied().fold(f64::INFINITY, f64::min);
        if min < self.dc_alpha / 2.0 {
            return Err(self.too_small(min));
        }
        Ok(())
    }
}
