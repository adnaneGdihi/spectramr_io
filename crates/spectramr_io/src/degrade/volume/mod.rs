//! Degradations on a 5-D `(B, C, D, H, W)` input (`apply_degradation(name, x, geometry=...)`): the
//! multislice and 3-D realisations of the registry's axes, behind one entry point,
//! [`apply_volume`]. The geometry (mode, voxel size, slice thickness, orders) is the call's.
//!
//! Ported: `through_plane_pve`, `off_resonance_slice_shift`, `spin_history` and
//! `inflow_enhancement` (multislice, 3-D) and `slice_crosstalk` (multislice) -- the five volume
//! axes the 2-D table refuses -- the noise family ([`noise`]), the receive chain ([`receive`];
//! `antialias_rolloff` is a fold), the 3-D k-space mask and window axes ([`kspace`]),
//! `fov_foldover` and the sequence blurs ([`sequence`]), 3-D CS ([`cs`]), the motion axes
//! ([`motion`]), the transmit, contrast and parallel-imaging axes ([`contrast`]), the metal,
//! chemical-shift, flow and gradient-hardware axes ([`chemistry`]), the field and geometry axes
//! ([`field_maps`]) and the axes whose owner
//! realisation is the 2-D kernel on the folded slices ([`per_slice`], which also states their
//! domain and checks: the 2-D call's). Every other registry axis has a volume realisation in the
//! owner that is not ported here and is refused by name ([`not_ported`]); a call it cannot serve
//! never degrades to a per-slice run. Order of checks, as the owner: unknown name (`Key`), mode (`Value`, the
//! owner's `UnsupportedAcquisitionMode` text), shape and dtype, option kinds and names (`Type`),
//! declared inputs, then θ (clamped to `[0, 1]`, NaN to 1), then the kernel, which validates its
//! own options before its θ = 0 shortcut.
//!
//! Domain: a complex input gives the owner's complex output; a real input is lifted to complex
//! once and `|y|` is returned, unless the op runs in the input's own dtype
//! ([`plan::VolPlan::keeps_real`]). Draws and seeding are the 2-D table's (`derive_axis_seed(master,
//! axis)`), equal to the owner's in distribution only unless the owner's draws are injected.
//! Peak memory: a complex copy of the input for a real input, plus what the kernel states.

pub(crate) mod crosstalk;
pub(crate) mod cs;
pub(crate) mod described;
pub(crate) mod fields;
pub mod geometry;
pub(crate) mod history;
mod history_steps;
pub(crate) mod inflow;
pub(crate) mod noise;
pub(crate) mod per_slice;
pub(crate) mod plan;
pub(crate) mod profile;
pub(crate) mod pve;
pub(crate) mod receive;
pub(crate) mod sequence;
pub(crate) mod slice_shift;
mod specs;
#[cfg(test)]
mod tests;
mod timing;
pub(crate) mod warp;

use super::super::core::error::{Error, Result};
use super::super::core::meta::Meta;
use super::super::kernels::math::elementwise::{magnitude_threads, map_chunks};
use super::super::rng::{DrawId, Item};
use super::burst::EmiBurst;
use super::chain_check::{REQUIRES, Requirement};
use super::coils::{CoilDropout, CorrelatedCoilNoise};
use super::interference::{Emi, SpikeNoise};
use super::noise::{ComplexGaussian, Rician};
use super::op::{Args, OpSpec, Refused, Spec, bind};
use super::receive::{Clipping, GainDrift, Quantization};
use super::table::{self, Source};
use super::windows::ResolutionSnr;
use super::{C32, Ctx, Data, DataMut, Draws, Inputs, Pool, check_option_kinds, clamp_theta};
use geometry::{Geometry, Mode};

/// What a volume kernel runs on: the call's shape, θ, geometry, draws and inputs.
pub(crate) struct Vol<'a> {
    pub shape: [usize; 5],
    pub theta: f64,
    pub geom: &'a Geometry,
    pub ctx: &'a Ctx<'a>,
    pub threads: usize,
}

/// A bound volume op: its plan for the call (`None`: the identity), after its own checks.
pub(crate) trait VolRun: Send + Sync {
    fn plan(&self, v: &Vol) -> Result<Option<plan::VolPlan>>;
}

type Bind = fn(&Args<'_>) -> Refused<Box<dyn VolRun>>;

struct VolOp {
    name: &'static str,
    modes: &'static [Mode],
    spec: &'static Spec,
    bind: Bind,
    draws: &'static [&'static str],
    inputs: &'static [&'static str],
    /// The owner's `unsupported_detail` for a mode the axis does not serve.
    detail: &'static [(Mode, &'static str)],
}

const MS: &[Mode] = &[Mode::Multislice2d];
const BOTH: &[Mode] = &[Mode::Multislice2d, Mode::Volume3d];

/// Reads `T`'s options and boxes it.
fn boxed<T: OpSpec + VolRun>(a: &Args<'_>) -> Refused<Box<dyn VolRun>> {
    Ok(Box::new(T::read(a)?))
}

macro_rules! op {
    ($t:ty, $modes:expr, $draws:expr, $inputs:expr, $detail:expr) => {
        VolOp {
            name: <$t as OpSpec>::SPEC.name,
            modes: $modes,
            spec: &<$t as OpSpec>::SPEC,
            bind: boxed::<$t>,
            draws: $draws,
            inputs: $inputs,
            detail: $detail,
        }
    };
}

const NO_DETAIL: &[(Mode, &str)] = &[];
const XTALK_3D: &[(Mode, &str)] = &[(
    Mode::Volume3d,
    "a 3-D slab is excited once as a whole, so there are no separate slice excitations to \
     saturate each other",
)];

const VOL_ONLY: &[Mode] = &[Mode::Volume3d];
const SPIKE_MS: &[(Mode, &str)] = &[(
    Mode::Multislice2d,
    "multislice spikes are the 2-D axis on each slice with its own draw",
)];

pub(crate) mod chemistry;
pub(crate) mod contrast;
pub(crate) mod field_maps;
mod ksample;
pub(crate) mod kspace;
pub(crate) mod motion;

fn ops() -> [VolOp; 16] {
    [
        op!(Clipping, BOTH, &[], &[], NO_DETAIL),
        op!(Quantization, BOTH, &[], &[], NO_DETAIL),
        op!(GainDrift, BOTH, &["rand"], &[], NO_DETAIL),
        op!(CoilDropout, BOTH, &["rand"], &[], NO_DETAIL),
        op!(EmiBurst, BOTH, &["start", "re", "im"], &[], NO_DETAIL),
        op!(
            CorrelatedCoilNoise,
            BOTH,
            &["re", "im"],
            &["coil_covariance"],
            NO_DETAIL
        ),
        op!(ComplexGaussian, BOTH, &["re", "im"], &[], NO_DETAIL),
        op!(Rician, BOTH, &["eta1", "eta2"], &[], NO_DETAIL),
        op!(Emi, BOTH, &["pos", "amp", "rows"], &[], NO_DETAIL),
        op!(SpikeNoise, VOL_ONLY, &["rand"], &[], SPIKE_MS),
        op!(ResolutionSnr, BOTH, &["re", "im"], &[], NO_DETAIL),
        op!(pve::ThroughPlanePve, BOTH, &[], &[], NO_DETAIL),
        op!(crosstalk::SliceCrosstalk, MS, &[], &[], XTALK_3D),
        op!(
            slice_shift::SliceShift,
            BOTH,
            &["rand"],
            &["b0_map_hz"],
            NO_DETAIL
        ),
        op!(history::SpinHistory, BOTH, &["rand"], &[], NO_DETAIL),
        op!(
            inflow::InflowEnhancement,
            BOTH,
            &["rand"],
            &["vessel_map"],
            NO_DETAIL
        ),
    ]
}

/// The axes whose volume realisation is ported, in the owner's order.
pub fn ported() -> Vec<&'static str> {
    let own: Vec<VolOp> = all_ops().collect();
    table::names(Source::Registry)
        .into_iter()
        .filter(|n| per_slice::folds(n) || own.iter().any(|o| o.name == *n))
        .collect()
}

/// Registry axes with a multislice or 3-D realisation in the owner that is not ported here.
pub fn not_ported() -> Vec<&'static str> {
    let done = ported();
    table::names(Source::Registry)
        .into_iter()
        .filter(|n| !done.contains(n))
        .collect()
}

/// One call. `shape` is `(B, C, D, H, W)`.
pub struct VolumeCall<'a> {
    pub name: &'a str,
    pub shape: [usize; 5],
    pub theta: f64,
    pub master_seed: Option<i128>,
    pub threads: usize,
    pub geometry: &'a Geometry,
}

/// Every op with a kernel of its own.
fn all_ops() -> impl Iterator<Item = VolOp> {
    ops()
        .into_iter()
        .chain(kspace::ops())
        .chain(motion::ops())
        .chain(contrast::ops())
        .chain(chemistry::ops())
        .chain(field_maps::ops())
}

/// Whether `name` has a kernel of its own in `mode` (else it may be a per-slice fold).
pub(crate) fn owns(name: &str, mode: Mode) -> bool {
    all_ops().any(|o| o.name == name && o.modes.contains(&mode))
}

fn lookup(name: &str) -> Result<VolOp> {
    if let Some(o) = all_ops().find(|o| o.name == name) {
        return Ok(o);
    }
    super::check_name(Source::Registry, name).or_else(|e| match e {
        Error::Key(_) => Err(e),
        // A refused 2-D name is not unknown here, and a ported 2-D one has no volume port.
        _ => Ok(()),
    })?;
    Err(Error::Value(format!(
        "degradation {name:?} has no volume realisation in spectramr_io (ported: {:?}); run it per \
         slice with degrade_into, or on the owner's torch path",
        ported()
    )))
}

/// A checked call: its bound op and the context it draws from.
pub(crate) struct Checked<'a> {
    pub kernel: Box<dyn VolRun>,
    pub ctx: Ctx<'a>,
}

/// Every check of a call before its op's own, in the owner's order (see the module doc), on `x`
/// and `out` of `lens` elements whose dtypes agree (`same_dtype`); binds the op's options.
pub(crate) fn check<'a>(
    call: &VolumeCall,
    lens: (usize, usize),
    same_dtype: bool,
    opts: &[(String, Meta)],
    draws: &'a Draws,
    inputs: &'a Inputs,
) -> Result<Checked<'a>> {
    let op = lookup(call.name)?;
    if !op.modes.contains(&call.geometry.mode) {
        let supported: Vec<&str> = op.modes.iter().map(|m| m.name()).collect();
        let detail = op
            .detail
            .iter()
            .find(|(m, _)| *m == call.geometry.mode)
            .map_or(String::new(), |(_, d)| format!("; {d}"));
        return Err(Error::Value(format!(
            "degradation {:?} does not support acquisition mode {}; supported: {}{detail}",
            call.name,
            call.geometry.mode.name(),
            supported.join(", ")
        )));
    }
    if !same_dtype {
        return Err(Error::Type("x and out must have the same dtype".into()));
    }
    let n: usize = call.shape.iter().product();
    let (xl, ol) = lens;
    if call.shape.contains(&0) || n != xl || xl != ol {
        return Err(Error::Value(format!(
            "shape {:?} does not match x ({xl}) and out ({ol}) elements, or has a zero dimension",
            call.shape
        )));
    }
    check_option_kinds(opts)?;
    if REQUIRES.contains(&(call.name, Requirement::Multicoil)) && call.shape[1] < 2 {
        return Err(Error::Value(format!(
            "degradation {:?} requires input multicoil but none was given",
            call.name
        )));
    }
    draws.check(op.draws)?;
    inputs.check(call.name, op.inputs)?;
    let [b, c, d, h, w] = call.shape;
    let master = call.master_seed.ok_or_else(|| {
        Error::Value(format!(
            "physics_registry/{} needs a master seed: the owner always seeds it",
            call.name
        ))
    })?;
    let stream = DrawId::Axis { scope: call.name }.stream(Item::Int(master))?;
    let ctx = Ctx {
        shape: [b, c, d, h * w],
        theta: clamp_theta(call.theta),
        stream: Some(stream),
        threads: call.threads.max(1),
        pool: Pool::Call,
        draws,
        inputs,
    };
    let kernel = bind(op.spec, opts, op.bind)?;
    Ok(Checked { kernel, ctx })
}

impl Checked<'_> {
    /// The op's plan for `call` (`None`: the identity).
    #[cfg_attr(not(feature = "cuda"), allow(dead_code))]
    pub(crate) fn plan(&self, call: &VolumeCall) -> Result<Option<plan::VolPlan>> {
        self.kernel.plan(&self.vol(call))
    }

    pub(crate) fn vol<'s>(&'s self, call: &'s VolumeCall) -> Vol<'s> {
        Vol {
            shape: call.shape,
            theta: self.ctx.theta,
            geom: call.geometry,
            ctx: &self.ctx,
            threads: self.ctx.threads,
        }
    }
}

/// Degrade the `(B, C, D, H, W)` `x` into `out` with `call.name` at `call.theta`.
pub fn apply_volume(
    call: &VolumeCall,
    x: Data,
    mut out: DataMut,
    opts: &[(String, Meta)],
    draws: &Draws,
    inputs: &Inputs,
) -> Result<()> {
    let (xl, ol, same) = match (&x, &out) {
        (Data::Complex(a), DataMut::Complex(b)) => (a.len(), b.len(), true),
        (Data::Real(a), DataMut::Real(b)) => (a.len(), b.len(), true),
        (Data::Complex(a), DataMut::Real(b)) => (a.len(), b.len(), false),
        (Data::Real(a), DataMut::Complex(b)) => (a.len(), b.len(), false),
    };
    if per_slice::applies(call) {
        per_slice::check_draws(call, draws)?;
        let (two_d, folded) = per_slice::fold(call, inputs)?;
        return super::apply(&two_d, x, out, opts, draws, &folded);
    }
    let ch = check(call, (xl, ol), same, opts, draws, inputs)?;
    let vol = ch.vol(call);
    let p = ch.kernel.plan(&vol)?;
    let threads = ch.ctx.threads;
    let unlifted = p.as_ref().filter(|p| p.keeps_real());
    match (x, &mut out, unlifted) {
        (Data::Complex(s), DataMut::Complex(o), _) => plan::run_host(p.as_ref(), &vol, s, o)?,
        (Data::Real(s), DataMut::Real(o), Some(p)) => plan::run_real(p, &vol, s, o)?,
        (Data::Real(s), DataMut::Real(o), None) => {
            let n = s.len();
            let mut z = vec![C32::new(0.0, 0.0); n];
            map_chunks(s, &mut z, threads, |a, d| {
                d.iter_mut()
                    .zip(a)
                    .for_each(|(o, &v)| *o = C32::new(v, 0.0));
            })?;
            let mut y = vec![C32::new(0.0, 0.0); n];
            plan::run_host(p.as_ref(), &vol, &z, &mut y)?;
            magnitude_threads(&y, o, threads)?;
        }
        _ => unreachable!("dtypes checked above"),
    }
    draws.check_used()
}
