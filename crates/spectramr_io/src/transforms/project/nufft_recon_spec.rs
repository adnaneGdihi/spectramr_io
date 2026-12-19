//! The options of `NufftAdjointRecon` (`nufft_recon`): its `Spec`, the build that reads and checks
//! them (image size, coordinates, density compensation, window), and the refusal of a plan the
//! float32 NUFFT cannot serve.

use super::super::super::core::dtype::DType;
use super::super::super::core::refusal::{Class, Refusal};
use super::super::super::kernels::nufft::Window;
use super::super::super::sample::args::{Args, Opt, Spec, Ty};
use super::super::super::sample::precision::PrecisionPlan;
use super::super::super::sample::subject::Meta;
use super::super::stage::StageSpec;
use super::nufft_recon::{Dcf, Layout, NAME, NufftRecon, Scaling, Size, Source};

fn value(text: String) -> Refusal {
    Refusal::owner(Class::Value, text)
}

/// `[H, W]` as two positive sizes.
pub(crate) fn size_of(m: &Meta) -> Option<(usize, usize)> {
    let (Meta::List(l) | Meta::Tuple(l)) = m else {
        return None;
    };
    let side = |m: &Meta| match m {
        Meta::Int(i) if *i > 0 => usize::try_from(*i).ok(),
        _ => None,
    };
    match l.as_slice() {
        [h, w] => Some((side(h)?, side(w)?)),
        _ => None,
    }
}

/// The refusal of a plan that holds float64 complex data, or serves float16 re/im channels.
pub fn refuse_double(plan: &PrecisionPlan) -> std::result::Result<(), Refusal> {
    if plan.target(DType::C64) != DType::C64 {
        return Err(value(format!(
            "{NAME}: precision 'double' (float64 k-space) is refused: kernels::nufft runs in \
             float32/complex64 only, and narrowing would change the owner's double-precision \
             recon"
        )));
    }
    if plan.float_dtype(DType::F32) == DType::F16 {
        return Err(value(format!(
            "{NAME}: precision 'half' (float16 k-space channels) is refused: kernels::nufft \
             reads float32 re/im channels only"
        )));
    }
    Ok(())
}

/// An optional text option, `None` when absent or given as `None`.
fn maybe_text<'a>(
    a: &'a Args<'_>,
    k: &'static str,
) -> std::result::Result<Option<&'a str>, Refusal> {
    match a.optional(k)? {
        None | Some(Meta::None) => Ok(None),
        Some(Meta::Str(v)) => Ok(Some(v.as_str())),
        Some(_) => Err(a.wrong_value(k)),
    }
}

impl StageSpec for NufftRecon {
    const SPEC: Spec = Spec {
        name: NAME,
        options: &[
            Opt::required("kspace_key", Ty::Text),
            Opt::required("keys", Ty::Texts),
            Opt::required("density_compensation", Ty::Text),
            Opt::optional("trajectory_scale", Ty::Maybe(&Ty::Number)),
            Opt::optional("axes_key", Ty::Maybe(&Ty::Text)),
            Opt::required("dcf_iterations", Ty::Int),
            Opt::required("grid_factor", Ty::Int),
            Opt::required("kernel_width", Ty::Int),
            Opt::required("kbwidth", Ty::Number),
            Opt::required("precision_mode", Ty::Text),
            Opt::optional("compute", Ty::Maybe(&Ty::Text)),
            Opt::optional("kspace_layout", Ty::Maybe(&Ty::Text)),
            Opt::optional("trajectory", Ty::Maybe(&Ty::Text)),
            Opt::optional("trajectory_key", Ty::Maybe(&Ty::Text)),
            Opt::optional("im_size", Ty::Maybe(&Ty::Ints)),
            Opt::optional("size_key", Ty::Maybe(&Ty::Text)),
        ],
    };

    fn build(a: &Args<'_>) -> std::result::Result<Self, Refusal> {
        let compute = maybe_text(a, "compute")?;
        let plan = PrecisionPlan::named(a.text("precision_mode")?, compute)
            .map_err(|e| value(e.to_string()))?;
        refuse_double(&plan)?;
        let fixed = a.optional("im_size")?.filter(|m| **m != Meta::None);
        let size = match (fixed, maybe_text(a, "size_key")?) {
            (Some(m), None) => {
                let (h, w) = size_of(m).ok_or_else(|| a.wrong_value("im_size"))?;
                Size::Fixed(h, w)
            }
            (None, Some(k)) => Size::Handed(k.to_owned()),
            _ => {
                return Err(value(format!(
                    "{NAME}: give exactly one of im_size and size_key"
                )));
            }
        };
        let scale = match a.optional("trajectory_scale")? {
            None | Some(Meta::None) => None,
            Some(Meta::Float(v)) => Some(*v),
            Some(Meta::Int(v)) => Some(*v as f64),
            Some(_) => return Err(a.wrong_value("trajectory_scale")),
        };
        let keys: Vec<String> = a.texts("keys")?.into_iter().map(str::to_owned).collect();
        if keys.is_empty() {
            return Err(a.wrong_value("keys"));
        }
        let positive = |k: &'static str| {
            let v = a.int(k)?;
            usize::try_from(v)
                .ok()
                .filter(|&v| v >= 1)
                .ok_or_else(|| value(format!("{NAME}: {k} must be >= 1, got {v}")))
        };
        let (iterations, grid_factor, width) = (
            positive("dcf_iterations")?,
            positive("grid_factor")?,
            positive("kernel_width")?,
        );
        let kbwidth = a.number("kbwidth")?;
        if !(kbwidth.is_finite() && kbwidth > 0.0) {
            return Err(a.wrong_value("kbwidth"));
        }
        let layout = Layout::parse(maybe_text(a, "kspace_layout")?.unwrap_or("acquisition_major"))
            .map_err(|e| value(e.to_string()))?;
        let key = maybe_text(a, "trajectory_key")?.map(str::to_owned);
        let coordinates =
            Source::parse(maybe_text(a, "trajectory")?, key).map_err(|e| value(e.to_string()))?;
        let built = coordinates == Source::GoldenAngle;
        let scaling = Scaling::parse(scale, maybe_text(a, "axes_key")?, built)
            .map_err(|e| value(e.to_string()))?;
        Ok(NufftRecon {
            kspace_key: a.text("kspace_key")?.to_owned(),
            layout,
            coordinates,
            keys,
            size,
            dcf: Dcf::parse(a.text("density_compensation")?).map_err(|e| value(e.to_string()))?,
            scaling,
            iterations,
            grid_factor,
            window: Window::kaiser_bessel(width, kbwidth),
        })
    }
}
