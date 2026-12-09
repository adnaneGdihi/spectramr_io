//! `CoilWhitening` built from the options its shell derives (`_plane_options`): the source, the
//! committed covariance as interleaved real and imaginary float64 values, and the non-coil keys.
//! The derived two are not user knobs, so the row lists only the public options.
//! Peak memory: the covariance values.

use super::super::super::core::refusal::Refusal;
use super::super::super::kernels::linalg::C64;
use super::super::super::sample::args::{Args, Opt, Spec, Ty};
use super::super::super::sample::subject::Meta;
use super::super::stage::StageSpec;
use super::whiten::CoilWhitening;

impl StageSpec for CoilWhitening {
    const SPEC: Spec = Spec {
        name: "CoilWhitening",
        options: &[
            Opt::required("source", Ty::Text),
            Opt::required("committed_cov", Ty::Any),
            Opt::required("non_coil", Ty::Texts),
        ],
    };

    fn build(a: &Args<'_>) -> Result<Self, Refusal> {
        let committed = match a.value("committed_cov")? {
            Meta::None => None,
            Meta::Floats { values, .. } if values.len() % 2 == 0 => Some(
                values
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .map(|&[re, im]| C64::new(re, im))
                    .collect(),
            ),
            _ => return Err(a.wrong_value("committed_cov")),
        };
        Ok(CoilWhitening {
            committed,
            source: a.text("source")?.to_owned(),
            non_coil: a
                .texts("non_coil")?
                .into_iter()
                .map(str::to_owned)
                .collect(),
        })
    }
}

#[cfg(test)]
#[path = "whiten_spec_tests.rs"]
mod tests;
