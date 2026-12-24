//! `SyntheticLesionTransform` built from its shell's options. Peak memory: the options.

use super::super::super::core::refusal::Refusal;
use super::super::super::sample::args::{Args, Opt, Spec, Ty};
use super::super::stage::StageSpec;
use super::lesion::{OP, SyntheticLesion};
use super::marker::maybe_int;

impl StageSpec for SyntheticLesion {
    const SPEC: Spec = Spec {
        name: OP,
        options: &[
            Opt::required("d_rho", Ty::Number),
            Opt::required("d_t1", Ty::Number),
            Opt::required("d_t2", Ty::Number),
            Opt::required("n_lesions", Ty::Int),
            Opt::required("radius_voxels", Ty::Any),
            Opt::required("intensity_jitter", Ty::Number),
            Opt::required("keys", Ty::Texts),
            Opt::required("require_tissue_params", Ty::Bool),
            Opt::required("seed", Ty::Maybe(&Ty::Int)),
            Opt::required("run_seed", Ty::Maybe(&Ty::Int)),
        ],
    };

    fn build(a: &Args<'_>) -> std::result::Result<Self, Refusal> {
        Ok(SyntheticLesion {
            shifts: [a.number("d_rho")?, a.number("d_t1")?, a.number("d_t2")?],
            n_lesions: usize::try_from(a.int("n_lesions")?)
                .map_err(|_| a.wrong_value("n_lesions"))?,
            radius_voxels: a.range("radius_voxels")?,
            intensity_jitter: a.number("intensity_jitter")?,
            keys: a.texts("keys")?.into_iter().map(str::to_owned).collect(),
            require_tissue_params: a.flag("require_tissue_params")?,
            seed: maybe_int(a, "seed")?,
            run_seed: maybe_int(a, "run_seed")?,
        })
    }
}
