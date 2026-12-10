//! The constructor checks of project stages, run where the owner's constructor ran them: a bad
//! option is refused with the owner's text, which prints the value as the caller gave it
//! (`str`/`repr` through `sample::pyrepr`), and comparisons follow Python's on ints, floats and
//! bools. An option name the spec does not list is refused by `Args` first.
//! Peak memory: the message string.

use super::super::super::coils::dropout::{
    min_coils_error, min_coils_ok, probability_error, probability_ok,
};
use super::super::super::core::error::Error;
use super::super::super::core::refusal::{Class, Refusal};
use super::super::super::sample::args::{Args, Opt, Spec, Ty};
use super::super::super::sample::pyrepr;
use super::super::super::sample::subject::Meta;

/// A rule over one call's options, raised at construction.
pub trait OptionCheck {
    const SPEC: Spec;
    fn run(a: &Args<'_>) -> Result<(), Refusal>;
}

pub(super) fn value(text: String) -> Refusal {
    Refusal::owner(Class::Value, text)
}

pub(super) fn owned(e: Error) -> Refusal {
    value(e.to_string())
}

/// `repr(v)` of a value the owner's message prints.
pub fn repr(v: &Meta) -> String {
    match v {
        Meta::List(l) => format!("[{}]", join(l)),
        Meta::Tuple(l) if l.len() == 1 => format!("({},)", join(l)),
        Meta::Tuple(l) => format!("({})", join(l)),
        Meta::Floats { values, .. } => format!("[{}]", join(&floats(values))),
        Meta::Map(kv) => {
            let items = kv
                .iter()
                .map(|(k, v)| format!("{}: {}", repr(&Meta::Str(k.clone())), repr(v)));
            format!("{{{}}}", items.collect::<Vec<_>>().join(", "))
        }
        m => pyrepr::scalar_repr(m).unwrap_or_else(|| format!("{m:?}")),
    }
}

fn floats(v: &[f64]) -> Vec<Meta> {
    v.iter().map(|x| Meta::Float(*x)).collect()
}

fn join(l: &[Meta]) -> String {
    l.iter().map(repr).collect::<Vec<_>>().join(", ")
}

/// `str(v)`.
pub fn text(v: &Meta) -> String {
    match v {
        Meta::Str(s) => s.clone(),
        m => repr(m),
    }
}

/// A number as Python compares it: an int, a float or a bool.
pub(super) fn num(k: &str, v: &Meta) -> Result<f64, Refusal> {
    match v {
        Meta::Int(i) => Ok(*i as f64),
        Meta::Float(x) => Ok(*x),
        Meta::Bool(b) => Ok(f64::from(u8::from(*b))),
        m => Err(Refusal::owner(
            Class::Type,
            format!("{k} must be a number, got {}", repr(m)),
        )),
    }
}

/// `float(v)`: a number, or a string Python parses.
pub(super) fn float(k: &str, v: &Meta) -> Result<f64, Refusal> {
    match v {
        Meta::Str(s) => s.trim().parse().map_err(|_| {
            value(format!(
                "could not convert string to float: {}",
                pyrepr::string(s)
            ))
        }),
        m => num(k, m),
    }
}

/// `int(v)`, as the owner's counts convert.
pub(super) fn int(k: &str, v: &Meta) -> Result<i128, Refusal> {
    match v {
        Meta::Str(s) => s.trim().parse().map_err(|_| {
            value(format!(
                "invalid literal for int() with base 10: {}",
                pyrepr::string(s)
            ))
        }),
        m => {
            let x = num(k, m)?;
            if x.is_finite() {
                Ok(x.trunc() as i128)
            } else {
                Err(value(format!("cannot convert {} to an integer", repr(m))))
            }
        }
    }
}

pub(super) fn truthy(v: &Meta) -> bool {
    match v {
        Meta::None => false,
        Meta::Bool(b) => *b,
        Meta::Int(i) => *i != 0,
        Meta::Float(x) => *x != 0.0,
        Meta::Str(s) => !s.is_empty(),
        Meta::List(l) | Meta::Tuple(l) => !l.is_empty(),
        Meta::Floats { values, .. } => !values.is_empty(),
        _ => true,
    }
}

macro_rules! rule {
    ($ty:ident, $name:literal, [ $( $opt:expr ),* ], |$a:ident| $body:block) => {
        pub struct $ty;
        impl OptionCheck for $ty {
            const SPEC: Spec = Spec { name: $name, options: &[ $( $opt ),* ] };
            fn run($a: &Args<'_>) -> Result<(), Refusal> $body
        }
    };
}

pub(super) use rule;

pub(super) const fn read(name: &'static str) -> Opt {
    Opt::required(name, Ty::Any)
}

rule!(
    AcquiredMeasurementCheck,
    "AcquiredMeasurement",
    [read("phase_encode_axis")],
    |a| {
        let pe = a.value("phase_encode_axis")?;
        match num("phase_encode_axis", pe) {
            Ok(x) if matches!(pe, Meta::Int(_) | Meta::Float(_)) && (x == -1.0 || x == -2.0) => {
                Ok(())
            }
            _ => Err(value(format!(
                "input_sampling='acquired' with data.coils.keep_measurement reads the mask off the \
             file along the phase-encode axis; declare data.acquisition.phase_encode_axis (-1 or \
             -2), got {}.",
                repr(pe)
            ))),
        }
    }
);

rule!(
    CoilDropoutCheck,
    "CoilDropout",
    [read("probability"), read("min_coils")],
    |a| {
        let (p, m) = (a.value("probability")?, a.value("min_coils")?);
        if !probability_ok(float("probability", p)?) {
            return Err(owned(probability_error(&text(p))));
        }
        if !min_coils_ok(int("min_coils", m)?) {
            return Err(owned(min_coils_error(&text(m))));
        }
        Ok(())
    }
);

rule!(
    PhaseResidualTransformCheck,
    "PhaseResidualTransform",
    [
        read("kernel_size"),
        Opt::any("keys"),
        Opt::any("output_key")
    ],
    |a| {
        let k = a.value("kernel_size")?;
        let x = num("kernel_size", k)?;
        if x < 1.0 || x.rem_euclid(2.0) == 0.0 {
            return Err(value(format!(
                "kernel_size must be a positive odd integer; got {}",
                text(k)
            )));
        }
        Ok(())
    }
);

rule!(
    ResolutionDegradationCheck,
    "ResolutionDegradation",
    [read("fractions")],
    |a| {
        let fr = a.value("fractions")?;
        let items: Vec<Meta> = match fr {
            Meta::List(l) | Meta::Tuple(l) => l.clone(),
            Meta::Floats { values, .. } => floats(values),
            m => {
                return Err(Refusal::owner(
                    Class::Type,
                    format!("fractions must be iterable, got {}", repr(m)),
                ));
            }
        };
        let mut bad = items.is_empty();
        for f in &items {
            let v = float("fractions", f)?;
            bad |= !(v > 0.0 && v <= 1.0);
        }
        if bad {
            return Err(value(format!(
                "fractions must be a non-empty list in (0, 1], got {}.",
                repr(&Meta::List(items))
            )));
        }
        Ok(())
    }
);

rule!(
    NoiseGateTransformCheck,
    "NoiseGateTransform",
    [
        read("keys"),
        Opt::any("threshold_percentile"),
        Opt::any("mask_value")
    ],
    |a| {
        if !truthy(a.value("keys")?) {
            return Err(value(
                "NoiseGateTransform needs at least one image key to gate.".into(),
            ));
        }
        Ok(())
    }
);

rule!(
    PhysicsSynchronizationCheck,
    "PhysicsSynchronization",
    [read("source_key"), Opt::any("kspace_key"), read("fft_norm")],
    |a| {
        let norm = a.value("fft_norm")?;
        if !matches!(norm, Meta::Str(s) if s == "ortho") {
            return Err(value(format!(
                "PhysicsSynchronization.fft_norm must be 'ortho' \u{2014} fft2c from \
                 infrastructure.physics.fft_ops is always ortho-normalised; got {}. \
                 (CLAUDE.md pitfall #15)",
                repr(norm)
            )));
        }
        if !truthy(a.value("source_key")?) {
            return Err(value(
                "PhysicsSynchronization needs an explicit source_key.".into(),
            ));
        }
        Ok(())
    }
);

rule!(
    RetrospectiveImageUndersamplingCheck,
    "RetrospectiveImageUndersampling",
    [
        read("acceleration"),
        read("center_fraction"),
        Opt::any("mask_type"),
        Opt::any("image_key"),
        Opt::any("target_key")
    ],
    |a| {
        let r = a.value("acceleration")?;
        if num("acceleration", r)? < 1.0 {
            return Err(value(format!("acceleration must be >= 1, got {}", text(r))));
        }
        let cf = a.value("center_fraction")?;
        let x = num("center_fraction", cf)?;
        if !(x > 0.0 && x <= 1.0) {
            return Err(value(format!(
                "center_fraction must be in (0, 1], got {}",
                text(cf)
            )));
        }
        Ok(())
    }
);
