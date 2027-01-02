//! `Sim2RankDegradationTransform` (`data/transforms/sim2rank_degradation.py:62`): one `(source,
//! axis)` of `degrade/` applied to `input` at severity θ, each depth slice an independent 2-D
//! slice. This stage writes no degradation: it permutes `(C, W, H, D)` into the canonical
//! `(D, C, PE, RO)` the entry point reads, draws `(θ, master seed)` per sample, calls
//! [`degrade::apply`] and permutes back (owner: `_slices`, `_draw`, `bound.run`).
//!
//! Equivalence: the kernel's own (`degrade/`, bitwise or its named tolerance); the layout and
//! the errors of [`degrade::apply`] are the owner's. Draws: the master seed (`fill_below`) and θ
//! (`fill_uniform_f64`) are Philox streams keyed `(run_seed, file_id, slice)` as
//! `per_sample_generator` (off the counter), equal in distribution only; for parity the owner's
//! replay as `Sim2RankDegradationTransform.theta` with `.master_seed`, and its kernel draws as
//! `.draws`. Built by `degrade_spec`. Record: the history entry carries what was applied, under
//! the owner's `applied_record` names `theta_applied` and `master_seed_applied`; replaying them
//! reproduces the call. Geometry: an op that declares `voxel_mm` gets `(slice, pe, ro)` from the
//! image's affine spacing (owner: `_geometry`), and a spacing that is not three positive finite
//! sizes raises. Refused by name: `input_keys` (not yet served), float64 images (the owner
//! computes in float32 via `working`), a negative real input (the owner's magnitude check), θ
//! outside `[0, 1]`. Peak memory: the canonical input and output, one copy each.

use super::super::super::core::error::{Error, Result};
use super::super::super::degrade::inputs::{Input, Values};
use super::super::super::degrade::{self, Call, Draws, Inputs, Pool, Source};
use super::super::super::rng::Stream;
use super::super::super::rng::replay::Replayed;
use super::super::super::sample::Image;
use super::super::super::sample::subject::{Entry, Meta, Subject};
use super::super::stage::{Stage, StageCtx};
use super::degrade_layout::{Layout, dims_of, on_canon};

/// The stream salt of the master seed and of θ (the owner's two keyed generators).
const MASTER: &str = "sim2rank_degradation|master";
/// The owner's name in an error text.
const WHO: &str = "sim2rank_degradation";
const THETA: &str = "sim2rank_degradation|theta";

pub struct Sim2Rank {
    pub source: Source,
    pub axis: String,
    /// `theta` as `(lo, hi)`; a value is `(v, v)` and draws nothing.
    pub theta: (f64, f64),
    /// `True` for TorchIO `W` (PE on the canonical PE axis), `False` for `H`.
    pub pe_w: bool,
    pub options: Vec<(String, Meta)>,
    pub run_seed: Option<i64>,
    /// Append the history entry (the shell's `parse_input`).
    pub record: bool,
}

/// The history tag, the shell's class name (its `_plane_templates` key).
pub const TAG: &str = "Sim2RankDegradationTransform";

/// The owner's kernel draws by name, float32 and float64 apart (a float32 array's values are
/// exact in float64 and narrowed back), replayed as `Sim2RankDegradationTransform.draws`.
pub struct KernelDraws(Vec<(String, Vec<f32>)>, Vec<(String, Vec<f64>)>);

impl Replayed for KernelDraws {
    fn want() -> String {
        "a dict of float32 or float64 arrays".into()
    }

    fn read(m: &Meta) -> Option<Self> {
        let Meta::Map(kv) = m else { return None };
        let (mut d32, mut d64) = (Vec::new(), Vec::new());
        for (name, v) in kv {
            match v {
                Meta::Floats {
                    values, f32: true, ..
                } => d32.push((name.clone(), values.iter().map(|&x| x as f32).collect())),
                Meta::Floats { values, .. } => d64.push((name.clone(), values.clone())),
                _ => return None,
            }
        }
        Some(KernelDraws(d32, d64))
    }
}

/// `(θ, master)` of the sample: the owner's `_draw`, the master first, then θ; or both replayed.
fn draws(s: &Subject<'_>, ctx: &mut StageCtx, st: &Sim2Rank) -> Result<(f64, i128)> {
    let theta = ctx.replayed_as::<f64>(TAG, "theta", 0)?;
    match (theta, ctx.replayed_as::<i128>(TAG, "master_seed", 0)?) {
        (Some(t), Some(m)) => return Ok((t, m)),
        (None, None) => {}
        _ => {
            return Err(Error::Value(
                "Sim2RankDegradationTransform parity injection needs both theta and master_seed"
                    .into(),
            ));
        }
    }
    ctx.open(TAG)?;
    fresh(st, |salt| {
        StageCtx::per_sample_stream(s, salt, st.run_seed, None)
    })
}

/// `(θ, master)` drawn from the sample's keyed streams (`stream(salt)`), the master first: the
/// one draw rule of the host stage and of a device batch item.
pub(crate) fn fresh(st: &Sim2Rank, stream: impl Fn(&str) -> Result<Stream>) -> Result<(f64, i128)> {
    let mut m = [0u64; 1];
    stream(MASTER)?.fill_below((1u64 << 31) - 1, 0, &mut m)?;
    let master = i128::from(m[0]);
    let (lo, hi) = st.theta;
    if hi == lo {
        return Ok((lo, master));
    }
    let mut u = [0f64; 1];
    stream(THETA)?.fill_uniform_f64(0, &mut u)?;
    Ok((lo + (hi - lo) * u[0], master))
}

/// The call's inputs: `voxel_mm` `(slice, pe, ro)` from the image's affine spacing (owner:
/// `_geometry`) for an op that declares it. The owner builds the geometry for every op, so the
/// spacing is checked for every op. No other input is served here (`input_keys` raises).
fn geometry(st: &Sim2Rank, img: &Image<'_>) -> Result<Inputs> {
    geometry_of(st, img.spacing())
}

/// [`geometry`] from the image's `(W, H, D)` spacing in mm.
pub(crate) fn geometry_of(st: &Sim2Rank, s: [f64; 3]) -> Result<Inputs> {
    let voxel = st.layout().voxel(s).to_vec();
    if !voxel.iter().all(|v| v.is_finite() && *v > 0.0) {
        return Err(Error::Value(format!(
            "sim2rank_degradation: the affine of subject['input'] gives spacing {s:?} mm (W, H, \
             D), which is not three positive sizes, so voxel_mm is not derivable for {}.",
            st.axis
        )));
    }
    if !degrade::reads_input(st.source, &st.axis, "voxel_mm")? {
        return Ok(Inputs::default());
    }
    Inputs::new(vec![Input {
        name: "voxel_mm".into(),
        shape: vec![3],
        values: Values::Real(voxel),
    }])
}

impl Sim2Rank {
    /// Each slice on its own.
    pub(crate) fn layout(&self) -> Layout {
        Layout {
            pe_w: self.pe_w,
            volume: false,
        }
    }
}

impl Stage for Sim2Rank {
    fn apply(&self, s: &mut Subject<'_>, ctx: &mut StageCtx) -> Result<()> {
        let img = s.image("input")?;
        let x = img.data();
        let layout = self.layout();
        let shape = layout.shape(dims_of(x, WHO, "input")?);
        let (theta, master) = draws(s, ctx, self)?;
        let recorded = if self.record {
            Some(i64::try_from(master).map_err(|_| {
                Error::Value(format!(
                    "sim2rank_degradation: master seed {master} exceeds int64"
                ))
            })?)
        } else {
            None
        };
        let pool = degrade::pooled(self.source, &self.axis)?.then_some(Pool::Call);
        let call = Call {
            source: self.source,
            name: &self.axis,
            shape,
            theta,
            master_seed: Some(master),
            threads: ctx.threads,
            pool,
            chain: &[],
        };
        let inputs = geometry(self, img)?;
        let given = match ctx.replayed_as::<KernelDraws>(TAG, "draws", 0)? {
            Some(KernelDraws(d32, d64)) => Draws::new(d32).with_f64(d64),
            None => Draws::new(Vec::new()).with_f64(Vec::new()),
        };
        let out = on_canon(x, layout, (WHO, "input"), ctx.threads, |x, o| {
            degrade::apply(&call, x, o, &self.options, &given, &inputs)
        })?;
        let mut new = img.clone();
        new.set_data(out)?;
        s.insert("input".into(), Entry::Image(new));
        if let Some(seed) = recorded {
            s.add_stage(
                TAG,
                vec![
                    ("theta_applied".into(), Meta::Float(theta)),
                    ("master_seed_applied".into(), Meta::Int(seed)),
                ],
            );
        }
        Ok(())
    }
}
