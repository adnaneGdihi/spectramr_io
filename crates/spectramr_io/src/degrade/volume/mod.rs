//! Degradations on a 5-D `(B, C, D, H, W)` input (`apply_degradation(name, x, geometry=...)`): the
//! multislice and 3-D realisations of the registry's axes, behind one entry point,
//! [`apply_volume`]. The geometry (mode, voxel size, slice thickness, orders) is the call's.
//!
//! Ported: `through_plane_pve`, `off_resonance_slice_shift`, `spin_history` and
//! `inflow_enhancement` (multislice, 3-D) and `slice_crosstalk` (multislice) -- the five volume
//! axes the 2-D table refuses. Every other registry axis has a volume realisation in the owner that is not
//! ported here and is refused by name ([`NOT_PORTED`]); a call it cannot serve never degrades to
//! a per-slice run. Order of checks, as the owner: unknown name (`Key`), mode (`Value`, the
//! owner's `UnsupportedAcquisitionMode` text), shape and dtype, option kinds and names (`Type`),
//! declared inputs, then θ (clamped to `[0, 1]`, NaN to 1), then the kernel, which validates its
//! own options before its θ = 0 shortcut.
//!
//! Domain: a complex input gives the owner's complex output; a real input is lifted to complex
//! once and `|y|` is returned. Draws and seeding are the 2-D table's (`derive_axis_seed(master,
//! axis)`), equal to the owner's in distribution only unless the owner's draws are injected.
//! Peak memory: a complex copy of the input for a real input, plus what the kernel states.

mod crosstalk;
mod fields;
pub mod geometry;
mod history;
mod inflow;
mod profile;
mod pve;
mod slice_shift;
#[cfg(test)]
mod tests;
mod timing;
mod warp;

use super::super::core::error::{Error, Result};
use super::super::core::meta::Meta;
use super::super::core::refusal::Refusal;
use super::super::kernels::math::elementwise::{magnitude_threads, map_chunks};
use super::super::rng::{DrawId, Item};
use super::op::{Args, OpSpec, Refused, Spec, bind, spec};
use super::table::{self, Source};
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

/// Run on the complex volume, `out` of the same length.
pub(crate) trait VolRun: Send + Sync {
    fn run(&self, v: &Vol, x: &[C32], out: &mut [C32]) -> Result<()>;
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

impl OpSpec for pve::ThroughPlanePve {
    const SPEC: Spec = spec!("through_plane_pve", []);
    fn read(_: &Args<'_>) -> Refused<Self> {
        Ok(Self)
    }
}

impl OpSpec for crosstalk::SliceCrosstalk {
    const SPEC: Spec = spec!(
        "slice_crosstalk",
        ["tr_ms", "t1_ms", "max_sigma_per_thickness"]
    );
    fn read(a: &Args<'_>) -> Refused<Self> {
        Ok(Self {
            tr_ms: positive_opt(a, "tr_ms", crosstalk::DEFAULT_TR_MS)?,
            t1_ms: positive_opt(a, "t1_ms", crosstalk::DEFAULT_T1_MS)?,
            max_sigma_per_thickness: a.opt("max_sigma_per_thickness", crosstalk::DEFAULT_SIGMA)?,
        })
    }
}

/// An option the owner checks `positive` (before its θ = 0 shortcut).
fn positive_opt(a: &Args<'_>, k: &'static str, default: f64) -> Refused<f64> {
    let (v, shown) = a.opt_shown(k, default)?;
    profile::positive(crosstalk::NAME, k, v, &shown).map_err(Refusal::of_error)
}

impl OpSpec for slice_shift::SliceShift {
    const SPEC: Spec = spec!(
        "off_resonance_slice_shift",
        [
            "bw_rf_hz",
            "peak_hz",
            "field_scale",
            "gradient_max_mT_per_m",
            "profile_field_scale"
        ]
    );
    fn read(a: &Args<'_>) -> Refused<Self> {
        let given = |k: &'static str| -> Refused<Option<(f64, String)>> {
            let (v, s) = a.opt_nullable_shown(k)?;
            Ok(v.map(|v| (v, s)))
        };
        Ok(Self {
            bw_rf_hz: a.opt_shown("bw_rf_hz", slice_shift::DEFAULT_BW_RF_HZ)?,
            peak_hz: given("peak_hz")?,
            field_scale: given("field_scale")?,
            gradient_max: given("gradient_max_mT_per_m")?,
            profile_field_scale: given("profile_field_scale")?,
        })
    }
}

impl OpSpec for inflow::InflowEnhancement {
    const SPEC: Spec = spec!(
        "inflow_enhancement",
        ["tr_ms", "t1_ms", "fa_deg", "max_velocity_cm_s"]
    );
    fn read(a: &Args<'_>) -> Refused<Self> {
        Ok(Self {
            tr_ms: a.opt_with_raw("tr_ms", 30.0)?,
            t1_ms: a.opt_with_raw("t1_ms", 1500.0)?,
            fa_deg: a.opt_with_raw("fa_deg", 30.0)?,
            max_velocity_cm_s: a.opt("max_velocity_cm_s", inflow::MAX_CM_S)?,
        })
    }
}

impl OpSpec for history::SpinHistory {
    const SPEC: Spec = spec!("spin_history", ["fa_deg", "tr_ms", "t1_ms", "peak_dz_mm"]);
    fn read(a: &Args<'_>) -> Refused<Self> {
        Ok(Self {
            fa_deg: a.opt_shown("fa_deg", 30.0)?,
            tr_ms: a.opt_shown("tr_ms", 50.0)?,
            t1_ms: a.opt_shown("t1_ms", 1000.0)?,
            peak_dz_mm: a.opt("peak_dz_mm", 5.0)?,
        })
    }
}

const NO_DETAIL: &[(Mode, &str)] = &[];
const XTALK_3D: &[(Mode, &str)] = &[(
    Mode::Volume3d,
    "a 3-D slab is excited once as a whole, so there are no separate slice excitations to \
     saturate each other",
)];

fn ops() -> [VolOp; 5] {
    [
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
    ops().iter().map(|o| o.name).collect()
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

fn lookup(name: &str) -> Result<VolOp> {
    if let Some(o) = ops().into_iter().find(|o| o.name == name) {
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

/// Degrade the `(B, C, D, H, W)` `x` into `out` with `call.name` at `call.theta`.
pub fn apply_volume(
    call: &VolumeCall,
    x: Data,
    mut out: DataMut,
    opts: &[(String, Meta)],
    draws: &Draws,
    inputs: &Inputs,
) -> Result<()> {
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
    let n: usize = call.shape.iter().product();
    let (xl, ol, same) = match (&x, &out) {
        (Data::Complex(a), DataMut::Complex(b)) => (a.len(), b.len(), true),
        (Data::Real(a), DataMut::Real(b)) => (a.len(), b.len(), true),
        (Data::Complex(a), DataMut::Real(b)) => (a.len(), b.len(), false),
        (Data::Real(a), DataMut::Complex(b)) => (a.len(), b.len(), false),
    };
    if !same {
        return Err(Error::Type("x and out must have the same dtype".into()));
    }
    if call.shape.contains(&0) || n != xl || xl != ol {
        return Err(Error::Value(format!(
            "shape {:?} does not match x ({xl}) and out ({ol}) elements, or has a zero dimension",
            call.shape
        )));
    }
    check_option_kinds(opts)?;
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
    let vol = Vol {
        shape: call.shape,
        theta: ctx.theta,
        geom: call.geometry,
        ctx: &ctx,
        threads: ctx.threads,
    };
    match (x, &mut out) {
        (Data::Complex(s), DataMut::Complex(o)) => kernel.run(&vol, s, o)?,
        (Data::Real(s), DataMut::Real(o)) => {
            let mut z = vec![C32::new(0.0, 0.0); n];
            map_chunks(s, &mut z, ctx.threads, |a, d| {
                d.iter_mut()
                    .zip(a)
                    .for_each(|(o, &v)| *o = C32::new(v, 0.0));
            })?;
            let mut y = vec![C32::new(0.0, 0.0); n];
            kernel.run(&vol, &z, &mut y)?;
            magnitude_threads(&y, o, ctx.threads)?;
        }
        _ => unreachable!("dtypes checked above"),
    }
    draws.check_used()
}
