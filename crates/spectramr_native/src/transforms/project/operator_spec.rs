//! `OperatorConsistentAugmentation`'s typed build (the shell's `_plane_options`, with the
//! sampler's Cholesky factor as float64 `(C, C, 2)` pairs) and its replayed draws: the element
//! `(group, (dy, dx))` and each key's `(D, PE, RO, C)` normals as complex pairs, both or neither.

use super::super::super::core::error::{Error, Result};
use super::super::super::core::refusal::{Class, Refusal};
use super::super::super::kernels::linalg::C64;
use super::super::super::rng::replay::{Named, Replayed};
use super::super::super::sample::args::{Args, Opt, Spec, Ty};
use super::super::super::sample::layout::PeAxis;
use super::super::stage::{StageCtx, StageSpec};
use super::marker::maybe_int;
use super::operator_consistent::{Given, OperatorConsistent};
use super::operator_sim::{Element, Group};

const TAG: &str = "OperatorConsistentAugmentation";

fn value(e: Error) -> Refusal {
    Refusal::owner(Class::Value, e.to_string())
}

impl StageSpec for OperatorConsistent {
    const SPEC: Spec = Spec {
        name: TAG,
        options: &[
            Opt::required("groups", Ty::Texts),
            Opt::required("sigma", Ty::Number),
            Opt::required("max_shift", Ty::Int),
            Opt::required("pe_axis", Ty::Text),
            Opt::required("kspace_keys", Ty::Texts),
            Opt::required("source_key", Ty::Text),
            Opt::required("run_seed", Ty::Maybe(&Ty::Int)),
            Opt::required("chol", Ty::Any),
            Opt::required("noise_scale", Ty::Number),
            Opt::required("non_coil", Ty::Texts),
        ],
    };

    /// The binding's reads in its order: the groups, then the PE axis.
    fn build(a: &Args<'_>) -> std::result::Result<Self, Refusal> {
        let groups = (a.texts("groups")?.into_iter())
            .map(|g| Group::parse(g).map_err(value))
            .collect::<std::result::Result<Vec<_>, _>>()?;
        let owned = |k| -> std::result::Result<Vec<String>, Refusal> {
            Ok(a.texts(k)?.into_iter().map(str::to_owned).collect())
        };
        let chol = Vec::<C64>::read(a.value("chol")?).ok_or_else(|| a.wrong_value("chol"))?;
        Ok(OperatorConsistent {
            groups,
            sigma: a.number("sigma")?,
            max_shift: a.int("max_shift")?,
            pe: PeAxis::parse(a.text("pe_axis")?).map_err(value)?,
            kspace_keys: owned("kspace_keys")?,
            source_key: a.text("source_key")?.to_owned(),
            run_seed: maybe_int(a, "run_seed")?,
            chol,
            noise_scale: a.number("noise_scale")?,
            non_coil: owned("non_coil")?,
        })
    }
}

/// The owner's element and noise, replayed together (neither counts a counter draw: both are
/// per-sample streams).
pub(super) fn replayed(ctx: &mut StageCtx) -> Result<Option<Given>> {
    let element = ctx.replayed_as::<(String, (i64, i64))>(TAG, "element", 0)?;
    let noise = ctx.replayed_as::<Named<Vec<C64>>>(TAG, "noise", 0)?;
    match (element, noise) {
        (None, None) => Ok(None),
        (Some((g, shift)), Some(Named(noise))) => Ok(Some(Given {
            element: Element {
                group: Group::parse(&g)?,
                shift,
            },
            noise,
        })),
        _ => Err(Error::Value(
            "OperatorConsistentAugmentation parity injection needs both element and noise".into(),
        )),
    }
}
