//! The constructor checks of `MetaTaskUndersample` and `ComplementaryRepMasking` (see `checks`),
//! with the owners' texts; each prints the value as the caller gave it.
//! Peak memory: the message string.

use super::super::super::core::refusal::{Class, Refusal};
use super::super::super::masks::rep::Mode;
use super::super::super::masks::rep_draw::Pattern;
use super::super::super::sample::args::{Args, Opt, Spec};
use super::super::super::sample::pyrepr;
use super::super::super::sample::subject::Meta;
use super::checks::{OptionCheck, float, read, repr, rule, value};

/// `float(v)`, with Python's text for the values it refuses by type.
fn py_float(k: &str, v: &Meta) -> Result<f64, Refusal> {
    let name = match v {
        Meta::None => "NoneType",
        Meta::List(_) => "list",
        Meta::Tuple(_) => "tuple",
        Meta::Map(_) => "dict",
        m => return float(k, m),
    };
    Err(Refusal::owner(
        Class::Type,
        format!("float() argument must be a string or a real number, not '{name}'"),
    ))
}

rule!(
    MetaTaskUndersampleCheck,
    "MetaTaskUndersample",
    [read("acceleration")],
    |a| {
        let v = a.value("acceleration")?;
        let finite = matches!(v, Meta::Int(_)) || matches!(v, Meta::Float(x) if x.is_finite());
        if matches!(v, Meta::None) || finite {
            return Ok(());
        }
        Err(value(format!(
            "MetaTaskUndersample acceleration must be a finite number or None, got {}.",
            repr(v)
        )))
    }
);

rule!(
    ComplementaryRepMaskingCheck,
    "ComplementaryRepMasking",
    [
        read("acceleration"),
        read("center_fraction"),
        read("mode"),
        Opt::any("seed"),
        Opt::any("pattern")
    ],
    |a| {
        a.optional("seed")?;
        let pattern = a.optional("pattern")?;
        let mode = a.value("mode")?;
        if !matches!(mode, Meta::Str(m) if Mode::NAMES.contains(&m.as_str())) {
            return Err(value(format!(
                "complementary_rep_masking: unknown mode {}. Valid: {}.",
                repr(mode),
                pyrepr::list(&Mode::NAMES)
            )));
        }
        let r = a.value("acceleration")?;
        let x = py_float("acceleration", r)?;
        if x < 1.0 || x.is_nan() {
            return Err(value(format!(
                "acceleration must be >= 1, got {}.",
                repr(r)
            )));
        }
        let cf = a.value("center_fraction")?;
        if !(0.0..1.0).contains(&py_float("center_fraction", cf)?) {
            return Err(value(format!(
                "center_fraction must be in [0, 1), got {}.",
                repr(cf)
            )));
        }
        if let (Some(Meta::Str(p)), Meta::Str(m)) = (pattern, mode) {
            let checked = Pattern::parse(p).and_then(|(p, _)| p.check(Mode::parse(m)?, x));
            checked.map_err(|e| value(e.to_string()))?;
        }
        Ok(())
    }
);
