//! `NonCartesianSimulationTransform` and `PhysicsInformedMasking` built from their shells'
//! options and the core handle each shell built (`Ty::Core`, a resource).
//! Peak memory: none beyond the stage.

use super::super::super::core::meta::Meta;
use super::super::super::core::refusal::Refusal;
use super::super::super::sample::args::{Args, Opt, Spec, Ty};
use super::super::stage::StageSpec;
use super::loader_mask::LoaderMask;
use super::non_cartesian::{Acquisitions, NAME, NonCartesian};
use super::physics_mask::{self, PhysicsMasking};

impl StageSpec for NonCartesian {
    const SPEC: Spec = Spec {
        name: NAME,
        options: &[
            Opt::required("acquisitions", Ty::Core),
            Opt::required("im_size", Ty::Maybe(&Ty::Ints)),
            Opt::required("enable_noise", Ty::Bool),
            Opt::required("noise_level", Ty::Number),
        ],
    };

    fn build(a: &Args<'_>) -> Result<Self, Refusal> {
        let im_size = match a.value("im_size")? {
            Meta::None => None,
            _ => match a.ints("im_size")?.as_slice() {
                &[h, w] => Some((h, w)),
                _ => return Err(a.wrong_value("im_size")),
            },
        };
        Ok(NonCartesian {
            acquisitions: a
                .core::<Acquisitions>("acquisitions")?
                .ok_or_else(|| a.wrong_value("acquisitions"))?,
            im_size,
            enable_noise: a.flag("enable_noise")?,
            noise_level: a.number("noise_level")?,
        })
    }
}

impl StageSpec for PhysicsMasking {
    const SPEC: Spec = Spec {
        name: physics_mask::NAME,
        options: &[Opt::required("mask", Ty::Core)],
    };

    fn build(a: &Args<'_>) -> Result<Self, Refusal> {
        a.core::<LoaderMask>("mask")?
            .map(|mask| PhysicsMasking { mask })
            .ok_or_else(|| a.wrong_value("mask"))
    }
}
