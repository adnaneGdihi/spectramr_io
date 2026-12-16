//! `SimulateULFFromQMaps`' typed build: the shell's `_plane_options`, with the operator
//! constants the owner leaves at their signature defaults (`alpha`, `thermal_scale`, the EMI
//! tones, whether the Maxwell phase is exactly 0). `enable_gnl` is read and not served, as before.

use super::super::super::core::refusal::{Class, Refusal};
use super::super::super::sample::args::{Args, Opt, Spec, Ty};
use super::super::stage::StageSpec;
use super::marker::maybe_int;
use super::qmap_ulf::QmapUlf;

impl StageSpec for QmapUlf {
    const SPEC: Spec = Spec {
        name: "SimulateULFFromQMaps",
        options: &[
            Opt::required("b0_source", Ty::Number),
            Opt::required("b0_target", Ty::Number),
            Opt::required("rho_map", Ty::Text),
            Opt::required("t1_map", Ty::Text),
            Opt::required("t2_map", Ty::Text),
            Opt::required("output_image", Ty::Text),
            Opt::required("render_target", Ty::Bool),
            Opt::required("target_image", Ty::Text),
            Opt::required("beta", Ty::Number),
            Opt::required("gamma_t2", Ty::Number),
            Opt::required("tr", Ty::Number),
            Opt::required("te", Ty::Number),
            Opt::required("enable_noise", Ty::Bool),
            Opt::required("enable_emi", Ty::Bool),
            Opt::required("enable_gnl", Ty::Bool),
            Opt::required("enable_maxwell", Ty::Bool),
            Opt::required("run_seed", Ty::Maybe(&Ty::Int)),
            Opt::required("alpha", Ty::Number),
            Opt::required("thermal_scale", Ty::Number),
            Opt::required("emi_frequencies", Ty::Any),
            Opt::required("emi_amplitudes", Ty::Any),
            Opt::required("maxwell_is_zero", Ty::Bool),
        ],
    };

    fn build(a: &Args<'_>) -> Result<Self, Refusal> {
        let freqs = a.numbers("emi_frequencies")?;
        let amps = a.numbers("emi_amplitudes")?;
        if freqs.len() != amps.len() {
            return Err(Refusal::owner(
                Class::Value,
                format!(
                    "SimulateULFFromQMaps: {} EMI frequencies for {} amplitudes",
                    freqs.len(),
                    amps.len()
                ),
            ));
        }
        let text = |k| -> Result<String, Refusal> { Ok(a.text(k)?.to_owned()) };
        a.flag("enable_gnl")?;
        let (maxwell, zero) = (a.flag("enable_maxwell")?, a.flag("maxwell_is_zero")?);
        Ok(QmapUlf {
            b0_source: a.number("b0_source")?,
            b0_target: a.number("b0_target")?,
            maps: [text("rho_map")?, text("t1_map")?, text("t2_map")?],
            output_image: text("output_image")?,
            render_target: a.flag("render_target")?,
            target_image: text("target_image")?,
            beta: a.number("beta")?,
            gamma_t2: a.number("gamma_t2")?,
            tr: a.number("tr")?,
            te: a.number("te")?,
            alpha: a.number("alpha")?,
            enable_noise: a.flag("enable_noise")?,
            enable_emi: a.flag("enable_emi")?,
            maxwell: maxwell && !zero,
            thermal_scale: a.number("thermal_scale")?,
            emi: freqs.into_iter().zip(amps).collect(),
            run_seed: maybe_int(a, "run_seed")?,
        })
    }
}
