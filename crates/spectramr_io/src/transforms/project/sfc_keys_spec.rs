//! `SfcKeys` from its options: the six `data.expose.*` flags (each optional, off when absent), the
//! `field_strength` default, the GLM regressor's length and the `conformal_map` options. An unknown option is refused by name.
//! Peak memory: the options.

use super::super::super::core::refusal::{Class, Refusal};
use super::super::super::sample::args::{Args, Opt, Spec, Ty};
use super::super::super::sample::subject::Meta;
use super::super::stage::StageSpec;
use super::sfc_keys::SfcKeys;
use super::sfc_keys_conformal::Conformal;

/// The default length of the GLM stimulus regressor (the wrapper's `glm_design_n_timepoints`).
pub const DESIGN_LENGTH: i64 = 32;

fn flag(a: &Args<'_>, k: &'static str) -> Result<bool, Refusal> {
    match a.optional(k)? {
        None => Ok(false),
        Some(Meta::Bool(b)) => Ok(*b),
        Some(_) => Err(a.wrong_value(k)),
    }
}

impl StageSpec for SfcKeys {
    const SPEC: Spec = Spec {
        name: "SfcConformalFmriKeys",
        options: &[
            Opt::optional("conformal_jacobian", Ty::Bool),
            Opt::optional("cortex_flatten_grid", Ty::Bool),
            Opt::optional("glm_design_matrix", Ty::Bool),
            Opt::optional("scanner_id", Ty::Bool),
            Opt::optional("site_id", Ty::Bool),
            Opt::optional("field_strength", Ty::Bool),
            Opt::optional("field_strength_default", Ty::Maybe(&Ty::Number)),
            Opt::optional("glm_design_n_timepoints", Ty::Int),
            Opt::optional("conformal_map", Ty::Maybe(&Ty::Text)),
            Opt::optional("dc_alpha", Ty::Maybe(&Ty::Number)),
            Opt::optional("conformal_radius", Ty::Maybe(&Ty::Number)),
            Opt::optional("conformal_mobius_alpha_re", Ty::Maybe(&Ty::Number)),
            Opt::optional("conformal_mobius_alpha_im", Ty::Maybe(&Ty::Number)),
            Opt::optional("conformal_mobius_theta", Ty::Maybe(&Ty::Number)),
        ],
    };

    fn build(a: &Args<'_>) -> Result<Self, Refusal> {
        let field_default = match a.optional("field_strength_default")? {
            None | Some(Meta::None) => None,
            Some(Meta::Int(i)) => Some(*i as f64),
            Some(Meta::Float(x)) => Some(*x),
            Some(_) => return Err(a.wrong_value("field_strength_default")),
        };
        let n = match a.optional("glm_design_n_timepoints")? {
            None => DESIGN_LENGTH,
            Some(Meta::Int(n)) => *n,
            Some(_) => return Err(a.wrong_value("glm_design_n_timepoints")),
        };
        let n_timepoints = usize::try_from(n).map_err(|_| {
            Refusal::owner(
                Class::Value,
                format!("SfcConformalFmriKeys glm_design_n_timepoints must be >= 0, got {n}"),
            )
        })?;
        let jacobian = flag(a, "conformal_jacobian")?;
        let conformal = Conformal::build(a, jacobian)?;
        Ok(SfcKeys {
            jacobian,
            grid: flag(a, "cortex_flatten_grid")?,
            design: flag(a, "glm_design_matrix")?,
            scanner: flag(a, "scanner_id")?,
            site: flag(a, "site_id")?,
            field_strength: flag(a, "field_strength")?,
            field_default,
            n_timepoints,
            conformal,
        })
    }
}
