//! Sim2Rank degradations (inventory section 10): the loader's `(source, axis)` operations as pure
//! kernels behind one entry point, [`apply`], which mirrors `apply_registry_axis` and the
//! `core_library` / `twin_native` binders of `data/transforms/sim2rank_sources.py`.
//!
//! Order of checks, as the owners: unknown name (`Key`), refused pair (`Value`, the owner's
//! reason), not yet ported (`Unsupported`), shape and dtype, declared requirement, option names
//! (`Type`, as the binder's signature check; any option on a core op is `Value`), then θ (clamped
//! `max(0, min(1, θ))` for the registry only, NaN becoming 1 as in Python), then the kernel, which
//! validates its own options before its θ = 0 shortcut. The output is in the input's domain:
//! `match_input_domain` for the registry (`|y|` for a real input, `polar(|y|, angle(x))` for a
//! magnitude op on a complex one), the input dtype for core ops.
//!
//! Input is the loader's canonical `(slices, C, PE, RO)`, complex64 or float32 (`SLICE_2D`).
//! Equivalence and draws: per kernel module. Peak memory: the output, plus one complex copy of
//! the input when a registry op runs on a real input, plus what the kernel states.

pub(crate) mod blur;
pub(crate) mod burst;
pub mod chain;
mod chain_check;
mod chain_options;
pub(crate) mod chemical;
pub(crate) mod coils;
mod covariance;
pub(crate) mod cs;
pub(crate) mod dipole;
mod domain;
pub(crate) mod draws;
pub(crate) mod drift;
pub(crate) mod factor;
pub(crate) mod fat_water;
pub(crate) mod field_contrast;
pub(crate) mod field_maps;
mod field_rescale;
pub(crate) mod fields;
pub(crate) mod flow;
pub(crate) mod fold;
mod gamma;
pub(crate) mod geometric;
pub(crate) mod geowarp;
pub(crate) mod gradwarp;
pub(crate) mod grid;
pub mod inputs;
pub(crate) mod interference;
pub(crate) mod kplan;
mod kscale;
pub(crate) mod kspace;
pub(crate) mod level;
pub(crate) mod lines;
pub(crate) mod magic;
pub mod markers;
pub(crate) mod metal;
pub(crate) mod motion;
pub(crate) mod noise;
pub(crate) mod offres;
pub(crate) mod offres_blur;
pub(crate) mod offres_inputs;
pub(crate) mod offres_setup;
pub(crate) mod op;
mod op_macros;
pub(crate) mod op_read;
pub(crate) mod phase;
pub(crate) mod poses;
pub(crate) mod receive;
pub(crate) mod regional;
pub(crate) mod respiratory;
pub(crate) mod sar;
pub(crate) mod sense;
pub(crate) mod sense_pi;
pub(crate) mod sequence;
pub mod served;
mod slab;
mod smooth;
pub(crate) mod spokes;
mod support;
pub(crate) mod table;
#[cfg(test)]
mod tests;
#[cfg(test)]
mod tests_chain;
#[cfg(test)]
mod tests_coils;
#[cfg(test)]
mod tests_lines;
#[cfg(test)]
mod tests_op;
#[cfg(test)]
mod tests_ops;
#[cfg(test)]
mod tests_poly2;
#[cfg(test)]
mod tests_pool;
#[cfg(test)]
mod tests_sense;
pub(crate) mod timing;
pub(crate) mod transmit;
pub(crate) mod transmit_prep;
pub(crate) mod transmit_signal;
pub(crate) mod twin;
pub(crate) mod twin_kwargs;
pub(crate) mod twin_levels;
pub(crate) mod twin_plan;
mod twin_side;
pub(crate) mod twin_stage;
pub(crate) mod twin_steps;
pub(crate) mod undersample;
pub mod volume;
pub(crate) mod warp;
pub(crate) mod windows;

pub use field_contrast::Ernst;
pub use interference::{add_tones, tone_table, tone_weight};
pub use warp::rotation_grid;

use super::core::error::{Error, Result};
use super::core::meta::Meta;
use super::core::shape::count;
use super::rng::{DrawId, Item, Stream};
use num_complex::Complex;

pub use chain::{ChainLink, DegradationChain, LinkRef, TwinConfig};
pub use chain_check::{Available, ChainError, REQUIRES, Requirement, dual_bank};
pub use draws::Draws;
pub use inputs::Inputs;
pub use table::{Listed, Source, Status, listing, names, status};
pub use twin_kwargs::{TwinDefaults, twin_defaults};
pub use twin_plan::{TwinPlan, apply_plan, apply_plan_side};
pub use twin_side::TwinSide;

pub type C32 = Complex<f32>;

/// The input, read-only.
#[derive(Clone, Copy)]
pub enum Data<'a> {
    Complex(&'a [C32]),
    Real(&'a [f32]),
}

/// The caller's output, of the input's dtype and length.
pub enum DataMut<'a> {
    Complex(&'a mut [C32]),
    Real(&'a mut [f32]),
}

impl DataMut<'_> {
    /// The same output, borrowed for a shorter call.
    pub fn reborrow(&mut self) -> DataMut<'_> {
        match self {
            DataMut::Complex(o) => DataMut::Complex(o),
            DataMut::Real(o) => DataMut::Real(o),
        }
    }
}

/// What a kernel did: `Identity` leaves the input as the answer (the owner returned `x`);
/// `Computed`, every lane computed, gets the canonical NaN written over it by the runner.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Applied {
    Done,
    Identity,
    Computed,
}

/// What a core-library statistic (the noise ops' σ, `contrast`'s mean) is taken over: the whole
/// call, as the owner does (`simulator.py`), or each sample alone. No default: the caller picks.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Pool {
    Call,
    Sample,
}

impl Pool {
    pub const NAMES: [(&str, Pool); 2] = [("call", Pool::Call), ("sample", Pool::Sample)];

    /// The number of groups the statistic is taken over in a call of `samples` samples.
    pub(crate) fn groups(self, samples: usize) -> usize {
        match self {
            Pool::Call => 1,
            Pool::Sample => samples,
        }
    }
}

/// One call. `shape` is `(B, C, H, W)`; `threads` bounds the parallel loops (the result does not
/// depend on it). `pool` is required by, and only read by, the ops that pool a statistic.
pub struct Call<'a> {
    pub source: Source,
    pub name: &'a str,
    pub shape: [usize; 4],
    pub theta: f64,
    /// `None` is an unscoped call: every op of the registry and core refuses it, and a twin stage
    /// may run only on injected draws.
    pub master_seed: Option<i128>,
    pub threads: usize,
    pub pool: Option<Pool>,
    /// Further twin stages to run with `name` (twin_native only), in the twin's order.
    pub chain: &'a [&'a str],
}

/// What a kernel reads: geometry, θ, its draws and its inputs; its options are its op's struct.
pub struct Ctx<'a> {
    pub shape: [usize; 4],
    pub theta: f64,
    stream: Option<Stream>,
    pub threads: usize,
    pub pool: Pool,
    pub draws: &'a Draws,
    pub inputs: &'a Inputs,
}

impl Ctx<'_> {
    /// The draw scope's stream. A random draw outside a scope raises: there is no fallback stream.
    pub fn stream(&self) -> Result<Stream> {
        self.stream.ok_or_else(draws::outside_scope)
    }

    /// Elements of one sample, `C * H * W`.
    pub fn per_sample(&self) -> usize {
        self.shape[1] * self.shape[2] * self.shape[3]
    }
}

/// `max(0.0, min(1.0, theta))` with Python's `min`/`max`: NaN gives 1.0, -0.0 gives 0.0.
fn clamp_theta(theta: f64) -> f64 {
    let hi = if theta < 1.0 { theta } else { 1.0 };
    if hi > 0.0 { hi } else { 0.0 }
}

/// The call's seed: `derive_seed(master, "degradation_axis", (scope,))` with the source's scope.
pub fn axis_seed(source: Source, name: &str, master_seed: i128) -> Result<u64> {
    let scope = source.scope(name);
    DrawId::Axis { scope: &scope }.seed(Item::Int(master_seed))
}

fn check_io(shape: [usize; 4], x: &Data, out: &DataMut) -> Result<()> {
    let n = count(&shape);
    let (xl, ol, same) = match (x, out) {
        (Data::Complex(a), DataMut::Complex(b)) => (a.len(), b.len(), true),
        (Data::Real(a), DataMut::Real(b)) => (a.len(), b.len(), true),
        (Data::Complex(a), DataMut::Real(b)) => (a.len(), b.len(), false),
        (Data::Real(a), DataMut::Complex(b)) => (a.len(), b.len(), false),
    };
    if !same {
        return Err(Error::Type("x and out must have the same dtype".into()));
    }
    if shape.contains(&0) {
        return Err(Error::Value(format!(
            "shape {shape:?} has a zero dimension; a degradation needs at least one sample, \
             coil and pixel"
        )));
    }
    if n != Some(xl) || xl != ol {
        return Err(Error::Value(format!(
            "shape {shape:?} does not match x ({xl}) and out ({ol}) elements"
        )));
    }
    Ok(())
}

/// Whether `name` pools a statistic, so a call to it must state its [`Pool`].
pub fn pooled(source: Source, name: &str) -> Result<bool> {
    table::lookup(source, name).map(|op| op.pooled)
}

/// The checks [`apply`] makes on the name alone (unknown, refused, not ported).
pub fn check_name(source: Source, name: &str) -> Result<()> {
    table::lookup(source, name).map(|_| ())
}

/// Whether `(source, name)` declares the named input (`table::needs`); the twin declares none.
pub fn reads_input(source: Source, name: &str, input: &str) -> Result<bool> {
    table::lookup(source, name).map(|op| op.inputs.contains(&input))
}

/// Degrade `x` into `out` with `call.name` of `call.source` at `call.theta`.
pub fn apply(
    call: &Call,
    x: Data,
    out: DataMut,
    opts: &[(String, Meta)],
    draws: &Draws,
    inputs: &Inputs,
) -> Result<()> {
    table::lookup(call.source, call.name)?;
    check_io(call.shape, &x, &out)?;
    let (op, ctx) = context(call, opts, draws, inputs)?;
    match op.kernel {
        table::Kernel::Bound(b) => b.apply(&ctx, opts, x, out),
        table::Kernel::Twin => {
            let stages: Vec<&str> = std::iter::once(call.name)
                .chain(call.chain.iter().copied())
                .collect();
            let lv = op::bind(&twin_kwargs::SPEC, opts, twin_levels::Levels::read)?;
            domain::run_gather(&ctx, |c, x, o| twin::chain(c, &lv, &stages, x, o), x, out)
        }
    }?;
    draws.check_used()
}

/// A map or array value is refused where options enter (`degrade_spec::opts_of`, the binding's
/// `opt_of`); only `acceleration` may be a list.
pub(crate) fn check_option_kinds(opts: &[(String, Meta)]) -> Result<()> {
    match opts
        .iter()
        .find(|(k, v)| k != "acceleration" && matches!(v, Meta::List(_) | Meta::Tuple(_)))
    {
        Some((k, _)) => Err(Error::Type(format!(
            "option {k:?} must be a number, a string, a bool or None"
        ))),
        None => Ok(()),
    }
}

/// Every check [`apply`] makes after the data's (name, options, requirements, pool, draws,
/// inputs, θ) and the call's draw scope: what a kernel on any device runs under.
pub(crate) fn context<'a>(
    call: &Call,
    opts: &[(String, Meta)],
    draws: &'a Draws,
    inputs: &'a Inputs,
) -> Result<(table::Op, Ctx<'a>)> {
    let op = table::lookup(call.source, call.name)?;
    check_option_kinds(opts)?;
    if op.multicoil && call.shape[1] < 2 {
        return Err(Error::Value(format!(
            "degradation {:?} requires input multicoil but none was given",
            call.name
        )));
    }
    if call.source == Source::Twin {
        twin_kwargs::check_opts(call.name, opts)?;
    } else if !call.chain.is_empty() {
        return Err(Error::Value(format!(
            "only twin_native stages chain; {} has no chain",
            call.source.label()
        )));
    }
    for (k, _) in opts.iter().filter(|_| call.source != Source::Twin) {
        if call.source == Source::Core {
            return Err(Error::Value(format!(
                "core_library op {:?} takes no axis_kwargs",
                call.name
            )));
        }
        if !op.names().contains(&k.as_str()) {
            return Err(Error::Type(format!(
                "axis {:?} rejects axis_kwargs [{k:?}]: unexpected keyword argument {k:?}",
                call.name
            )));
        }
    }
    let pool = match (op.pooled, call.pool) {
        (true, Some(p)) => p,
        (false, None) => Pool::Call,
        (true, None) => {
            return Err(Error::Value(format!(
                "{:?} pools a statistic: pass pool 'call' (over the whole call, as the owner) or \
                 'sample' (each sample alone)",
                call.name
            )));
        }
        (false, Some(_)) => {
            return Err(Error::Value(format!(
                "{:?} pools no statistic, so pool is not read",
                call.name
            )));
        }
    };
    if call.source != Source::Twin {
        draws.check(op.draws)?;
    }
    inputs.check(call.name, op.inputs)?;
    let theta = match call.source {
        Source::Registry => clamp_theta(call.theta),
        _ => call.theta,
    };
    let ctx = Ctx {
        shape: call.shape,
        theta,
        stream: match (call.master_seed, call.source) {
            (Some(m), _) => {
                let scope = call.source.scope(call.name);
                Some(DrawId::Axis { scope: &scope }.stream(Item::Int(m))?)
            }
            (None, Source::Twin) => None,
            (None, s) => {
                return Err(Error::Value(format!(
                    "{}/{} needs a master seed: the owner always seeds it",
                    s.label(),
                    call.name
                )));
            }
        },
        threads: call.threads.max(1),
        pool,
        draws,
        inputs,
    };
    Ok((op, ctx))
}
