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

mod blur;
mod burst;
mod chemical;
mod coils;
mod covariance;
mod cs;
mod dipole;
mod domain;
mod draws;
mod drift;
mod fat_water;
mod field_contrast;
mod field_maps;
mod fields;
mod flow;
mod fold;
mod geometric;
mod geowarp;
mod gradwarp;
mod grid;
pub mod inputs;
mod interference;
mod kspace;
mod level;
mod lines;
mod magic;
mod metal;
mod motion;
mod noise;
mod offres;
mod op;
mod op_read;
mod phase;
mod receive;
mod regional;
mod respiratory;
mod sar;
mod sense;
mod sense_pi;
mod sequence;
mod slab;
mod smooth;
mod spokes;
mod support;
mod table;
#[cfg(test)]
mod tests;
#[cfg(test)]
mod tests_coils;
#[cfg(test)]
mod tests_lines;
#[cfg(test)]
mod tests_offres;
#[cfg(test)]
mod tests_op;
#[cfg(test)]
mod tests_ops;
#[cfg(test)]
mod tests_pool;
#[cfg(test)]
mod tests_sense;
mod timing;
mod transmit;
mod transmit_prep;
mod transmit_signal;
mod twin;
mod twin_kwargs;
mod twin_levels;
mod twin_plan;
mod undersample;
mod warp;
mod windows;

pub use field_contrast::Ernst;
pub use interference::{add_tones, tone_table};
pub use warp::rotation_grid;

use super::core::error::{Error, Result};
use super::rng::{DrawId, Item, Stream};
use num_complex::Complex;

pub use draws::Draws;
pub use inputs::Inputs;
pub use table::{Listed, Source, Status, listing, names, status};
pub use twin_kwargs::{TwinDefaults, twin_defaults};
pub use twin_plan::{TwinPlan, apply_plan};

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

/// What a kernel did: `Identity` leaves the input as the answer (the owner returned `x`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Applied {
    Done,
    Identity,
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

/// An axis kwarg's value: a number, a string (an enumerated option) or Python's `None`.
#[derive(Clone, Debug, PartialEq)]
pub enum Opt {
    Num(f64),
    /// A Python `int`, kept apart for the owners' `isinstance(v, int)` checks.
    Int(i64),
    /// A Python `bool`: an `int` to every reader except the checks whose owner refuses one
    /// (`isinstance(v, bool)`: `check_positive`, `_positive`, the TSE train length).
    Bool(bool),
    Str(String),
    Null,
    /// A Python list or tuple of the above (`acceleration`).
    List(Vec<Opt>),
}

impl Opt {
    /// Python's `repr` of the value, for messages that quote the owner's.
    pub fn py_repr(&self) -> String {
        match self {
            Opt::List(v) => {
                let items: Vec<String> = v.iter().map(Opt::py_repr).collect();
                format!("({})", items.join(", "))
            }
            Opt::Num(v) if v.is_finite() && v.fract() == 0.0 => format!("{v:.1}"),
            Opt::Num(v) => format!("{v}"),
            Opt::Int(v) => format!("{v}"),
            Opt::Bool(b) => (if *b { "True" } else { "False" }).to_owned(),
            Opt::Str(v) => format!("{v:?}").replace('"', "'"),
            Opt::Null => "None".to_owned(),
        }
    }
}

/// What a kernel reads: geometry, θ, its options and its draws.
pub struct Ctx<'a> {
    pub shape: [usize; 4],
    pub theta: f64,
    stream: Option<Stream>,
    pub threads: usize,
    pub pool: Pool,
    opts: &'a [(String, Opt)],
    pub draws: &'a Draws,
    pub inputs: &'a Inputs,
}

impl Ctx<'_> {
    /// The draw scope's stream. A random draw outside a scope raises: there is no fallback stream.
    pub fn stream(&self) -> Result<Stream> {
        self.stream.ok_or_else(draws::outside_scope)
    }

    fn find(&self, name: &str) -> Option<&Opt> {
        self.opts.iter().find(|(k, _)| k == name).map(|(_, v)| v)
    }

    fn wrong(name: &str, want: &str, v: &Opt) -> Error {
        Error::Type(format!("option {name:?} must be {want}, got {v:?}"))
    }

    /// Whether `name` was given as a Python `bool` (refused where the owner checks for one).
    pub fn is_bool(&self, name: &str) -> bool {
        matches!(self.find(name), Some(Opt::Bool(_)))
    }

    /// The option `name` as given, for checks that quote the owner's `repr`.
    pub fn opt_raw(&self, name: &str) -> Option<&Opt> {
        self.find(name)
    }

    /// The number `name` when given.
    pub fn opt_given(&self, name: &str) -> Result<Option<f64>> {
        match self.find(name) {
            None => Ok(None),
            Some(Opt::Num(v)) => Ok(Some(*v)),
            Some(Opt::Int(v)) => Ok(Some(*v as f64)),
            Some(Opt::Bool(b)) => Ok(Some(f64::from(u8::from(*b)))),
            Some(v) => Err(Self::wrong(name, "a number", v)),
        }
    }

    /// The number `name`, or the owner's default.
    pub fn opt(&self, name: &str, default: f64) -> Result<f64> {
        Ok(self.opt_given(name)?.unwrap_or(default))
    }

    /// The number `name`, `None` when absent or given as `None`.
    pub fn opt_nullable(&self, name: &str) -> Result<Option<f64>> {
        match self.find(name) {
            Some(Opt::Null) => Ok(None),
            _ => self.opt_given(name),
        }
    }

    /// The number `name`, or the owner's default when absent or `None`.
    pub fn opt_or_none(&self, name: &str, default: f64) -> Result<f64> {
        match self.find(name) {
            Some(Opt::Null) => Ok(default),
            _ => self.opt(name, default),
        }
    }

    /// The Python `int` `name` (default when absent); `Err(value)` when given as anything else.
    pub fn opt_int(&self, name: &str, default: i64) -> std::result::Result<i64, &Opt> {
        match self.find(name) {
            None => Ok(default),
            Some(Opt::Int(v)) => Ok(*v),
            Some(Opt::Bool(b)) => Ok(i64::from(*b)),
            Some(v) => Err(v),
        }
    }

    /// The string `name`, or the owner's default.
    pub fn opt_str<'s>(&'s self, name: &str, default: &'s str) -> Result<&'s str> {
        match self.find(name) {
            None => Ok(default),
            Some(Opt::Str(v)) => Ok(v),
            Some(v) => Err(Self::wrong(name, "a string", v)),
        }
    }

    /// The string `name`, or the owner's default when absent or `None`.
    pub fn opt_name<'s>(&'s self, name: &str, default: &'s str) -> Result<&'s str> {
        match self.find(name) {
            Some(Opt::Null) => Ok(default),
            _ => self.opt_str(name, default),
        }
    }

    /// The count `name` (a non-negative integer), `None` when absent or `None`.
    pub fn opt_count(&self, name: &str) -> Result<Option<usize>> {
        match self.find(name) {
            None | Some(Opt::Null) => Ok(None),
            Some(Opt::Num(v)) if *v >= 0.0 && v.fract() == 0.0 => Ok(Some(*v as usize)),
            Some(Opt::Int(v)) if *v >= 0 => Ok(Some(*v as usize)),
            Some(Opt::Bool(b)) => Ok(Some(usize::from(*b))),
            Some(v) => Err(Self::wrong(name, "a non-negative integer or None", v)),
        }
    }

    /// `(override, endpoint)`: the θ-scaled `over` when given, and the θ = 1 `endpoint` (default
    /// `default`); both given with a changed endpoint raises, as `reject_override_with_endpoint`.
    pub fn endpoint_override(
        &self,
        axis: &str,
        over: &str,
        endpoint: &str,
        default: f64,
    ) -> Result<(Option<f64>, f64)> {
        let (given, value) = (self.opt_given(over)?, self.opt(endpoint, default)?);
        if given.is_some() && value != default {
            return Err(Error::Value(format!(
                "{axis}: {over} (the theta-scaled value itself) and {endpoint}={value:?} \
                 (a non-default theta=1 endpoint) cannot be combined; pass one"
            )));
        }
        Ok((given, value))
    }

    /// Python's `str` of the option `name` as given (`default` when absent), for messages that
    /// format the value with `{}` rather than `!r` (`nan`, `inf` as Python writes them).
    pub fn shown(&self, name: &str, default: f64) -> String {
        let num = |v: f64| match v {
            v if v.is_nan() => "nan".to_owned(),
            v if v.is_infinite() => (if v > 0.0 { "inf" } else { "-inf" }).to_owned(),
            v => Opt::Num(v).py_repr(),
        };
        match self.find(name) {
            None => num(default),
            Some(Opt::Num(v)) => num(*v),
            Some(o) => o.py_repr(),
        }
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
    let n = shape.iter().try_fold(1usize, |a, &d| a.checked_mul(d));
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
    opts: &[(String, Opt)],
    draws: &Draws,
    inputs: &Inputs,
) -> Result<()> {
    let op = table::lookup(call.source, call.name)?;
    check_io(call.shape, &x, &out)?;
    if let Some((k, _)) = opts
        .iter()
        .find(|(k, v)| matches!(v, Opt::List(_)) && k != "acceleration")
    {
        return Err(Error::Type(format!(
            "option {k:?} must be a number, a string, a bool or None"
        )));
    }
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
        if !op.opts.contains(&k.as_str()) {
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
        opts,
        draws,
        inputs,
    };
    match op.kernel {
        table::Kernel::Complex(f) => domain::run_complex(&ctx, f, x, out),
        table::Kernel::Bound(op::Bound::Complex(bind, spec)) => {
            let k = op::bind(spec, opts, bind)?;
            domain::run_complex(&ctx, |c, buf| k.run(c, buf), x, out)
        }
        table::Kernel::Magnitude(f) => domain::run_magnitude(&ctx, f, x, out),
        table::Kernel::Core(f) => domain::run_core(&ctx, f, x, out),
        table::Kernel::CoreGather(f) => domain::run_core_gather(&ctx, f, x, out),
        table::Kernel::Gather(f) => domain::run_gather(&ctx, f, x, out),
        table::Kernel::Twin => {
            let stages: Vec<&str> = std::iter::once(call.name)
                .chain(call.chain.iter().copied())
                .collect();
            domain::run_gather(&ctx, |c, x, o| twin::chain(c, &stages, x, o), x, out)
        }
    }?;
    draws.check_used()
}
