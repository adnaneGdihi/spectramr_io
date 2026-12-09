//! `EnsureSpatialConsistency` built from its shell's `reference_affine` (float64, as the shell's
//! `np.asarray(..., float64)` gives it) and `BundleMultiEcho` from the per-call values its shell
//! derives: the read echoes (a tensor list resource), the compute dtype, the TE count and the
//! validate flag. Equivalence: bitwise; only where the options come from changes.
//! Peak memory: the 16 affine values; the echoes are borrowed.

use super::super::super::core::dtype::DType;
use super::super::super::core::refusal::{Class, Refusal};
use super::super::super::sample::args::{Args, Opt, Spec, Ty};
use super::super::super::sample::subject::Meta;
use super::super::stage::StageSpec;
use super::bookkeeping::EnsureSpatialConsistency;
use super::multi_echo::BundleMultiEcho;

impl StageSpec for EnsureSpatialConsistency {
    const SPEC: Spec = Spec {
        name: "EnsureSpatialConsistency",
        options: &[Opt::required("reference_affine", Ty::Any)],
    };

    fn build(a: &Args<'_>) -> Result<Self, Refusal> {
        let Meta::Floats { shape, values, .. } = a.value("reference_affine")? else {
            return Err(a.wrong_value("reference_affine"));
        };
        if shape.as_slice() != [4, 4] || values.len() != 16 {
            return Err(Refusal::owner(
                Class::Value,
                "EnsureSpatialConsistency reference_affine must be 4x4",
            ));
        }
        let mut affine = [[0.0; 4]; 4];
        for (row, chunk) in affine.iter_mut().zip(values.as_chunks::<4>().0) {
            *row = *chunk;
        }
        Ok(EnsureSpatialConsistency { affine })
    }
}

impl StageSpec for BundleMultiEcho {
    const SPEC: Spec = Spec {
        name: "BundleMultiEcho",
        options: &[
            Opt::required("echoes", Ty::ArrayList),
            Opt::required("compute", Ty::Text),
            Opt::required("te_len", Ty::Maybe(&Ty::Int)),
            Opt::required("validate", Ty::Bool),
        ],
    };

    fn build(a: &Args<'_>) -> Result<Self, Refusal> {
        let compute = match a.text("compute")? {
            "float32" => DType::F32,
            "float64" => DType::F64,
            c => {
                return Err(Refusal::owner(
                    Class::Value,
                    format!("compute must be float32 or float64, got {c:?}"),
                ));
            }
        };
        let te_len = match a.value("te_len")? {
            Meta::None => None,
            Meta::Int(n) => Some(usize::try_from(*n).map_err(|_| a.wrong_value("te_len"))?),
            _ => return Err(a.wrong_value("te_len")),
        };
        let echoes = a
            .array_list("echoes")?
            .ok_or_else(|| a.wrong_value("echoes"))?
            .to_vec();
        Ok(BundleMultiEcho {
            echoes,
            compute,
            te_len,
            validate: a.flag("validate")?,
        })
    }
}

#[cfg(test)]
#[path = "bookkeeping_spec_tests.rs"]
mod tests;
