//! The plane's structured refusals: what was refused, which Python exception it raises, and the one
//! text it prints. A refusal becomes an `Error` (the variant that names its exception) and the
//! binding's `plane::err` maps that to the class; no site picks a class by hand.

use super::error::Error;
use super::names::List;
use super::refusal_replay::ReplayFault;
use std::fmt;

/// The Python exception a refusal raises.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Class {
    Io,
    Value,
    Index,
    Key,
    Type,
    NotImplemented,
    Runtime,
    Overflow,
    Memory,
}

impl Class {
    /// The name of the exception class the binding raises.
    pub fn exception(self) -> &'static str {
        match self {
            Class::Io => "OSError",
            Class::Value => "ValueError",
            Class::Index => "IndexError",
            Class::Key => "KeyError",
            Class::Type => "TypeError",
            Class::NotImplemented => "NotImplementedError",
            Class::Runtime => "RuntimeError",
            Class::Overflow => "OverflowError",
            Class::Memory => "MemoryError",
        }
    }

    pub fn error(self, text: String) -> Error {
        match self {
            Class::Io => Error::Io(text),
            Class::Value => Error::Value(text),
            Class::Index => Error::Index(text),
            Class::Key => Error::Key(text),
            Class::Type => Error::Type(text),
            Class::NotImplemented => Error::Unsupported(text),
            Class::Runtime => Error::Runtime(text),
            Class::Overflow => Error::Overflow(text),
            Class::Memory => Error::Memory(text),
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Refusal {
    /// `ValueError`: `name` is not one of `legal`; `template` is the owner's sentence, with
    /// `{name:?}`, `{name}` and `{legal}` (rendered as `list`) filled in.
    UnknownName {
        template: String,
        name: String,
        legal: Vec<String>,
        list: List,
    },
    /// `ValueError`: option `option` breaks `rule` (`must be ...`).
    Option { option: String, rule: String },
    /// `TypeError`: `what` is not served for `dtype`.
    Dtype { what: String, dtype: String },
    /// `NotImplementedError`: plane class `class` does not serve `text`; the port table says so.
    NotPorted { class: String, text: String },
    /// `RuntimeError`: `op` draws and no draw scope is open.
    NoScope { op: String },
    /// `RuntimeError`: `op` draws and the scope carries no seed.
    NoSeed { op: String },
    /// `ValueError`: `what` has shape `got`, the result is `want`.
    Shape {
        what: String,
        got: Vec<usize>,
        want: Vec<usize>,
    },
    /// `TypeError`: the call needs Python inputs the shell did not give `kind`; a chain mount runs
    /// the member as a Python step instead.
    NeedsPython { kind: String },
    /// `ValueError`: an injected draw the replay store refuses (unknown, duplicate, unconsumed).
    Replay(ReplayFault),
    /// A text a parity test pins, in the exception class its owner raises.
    Owner { class: Class, text: String },
}

impl Refusal {
    pub fn unknown(template: &str, name: &str, legal: &[&str], list: List) -> Self {
        Refusal::UnknownName {
            template: template.to_owned(),
            name: name.to_owned(),
            legal: legal.iter().map(|s| (*s).to_owned()).collect(),
            list,
        }
    }

    /// `what` of plane `class`, which the owner file `owner` serves and the plane does not.
    pub fn not_ported(class: &str, owner: &str, what: &str) -> Self {
        Self::unserved(
            class,
            format!("{what} is not ported yet (data/datasets/{owner} serves it)"),
        )
    }

    /// `what` is not served, for `reason` when the owner's text gives one.
    pub fn not_served(class: &str, what: &str, reason: Option<&str>) -> Self {
        let tail = reason.map_or_else(String::new, |r| format!(" ({r})"));
        Self::unserved(class, format!("{what} is not served{tail}"))
    }

    /// A sentence of the port table: `text` of plane `class` is refused.
    pub fn unserved(class: &str, text: String) -> Self {
        Refusal::NotPorted {
            class: class.to_owned(),
            text,
        }
    }

    pub fn owner(class: Class, text: impl Into<String>) -> Self {
        Refusal::Owner {
            class,
            text: text.into(),
        }
    }

    /// An owner check's `Error` reached while building a stage, its class and text kept; a class
    /// with no `Class` (`Skip`, `MklUnavailable`) is a runtime refusal.
    pub fn of_error(e: Error) -> Self {
        let (class, text) = match e {
            Error::Io(m) => (Class::Io, m),
            Error::Value(m) => (Class::Value, m),
            Error::Index(m) => (Class::Index, m),
            Error::Key(m) => (Class::Key, m),
            Error::Type(m) => (Class::Type, m),
            Error::Unsupported(m) => (Class::NotImplemented, m),
            Error::Overflow(m) => (Class::Overflow, m),
            Error::Memory(m) => (Class::Memory, m),
            Error::Runtime(m) | Error::Skip(m) | Error::MklUnavailable(m) => (Class::Runtime, m),
        };
        Refusal::owner(class, text)
    }

    pub fn class(&self) -> Class {
        match self {
            Refusal::UnknownName { .. }
            | Refusal::Option { .. }
            | Refusal::Shape { .. }
            | Refusal::Replay(_) => Class::Value,
            Refusal::Dtype { .. } | Refusal::NeedsPython { .. } => Class::Type,
            Refusal::NotPorted { .. } => Class::NotImplemented,
            Refusal::NoScope { .. } | Refusal::NoSeed { .. } => Class::Runtime,
            Refusal::Owner { class, .. } => *class,
        }
    }
}

/// `template` with `{name:?}`, `{name}` and `{legal}` replaced in one pass.
fn fill(template: &str, name: &str, legal: &str) -> String {
    let mut out = String::with_capacity(template.len() + legal.len());
    let mut rest = template;
    while let Some(at) = rest.find('{') {
        out.push_str(&rest[..at]);
        rest = &rest[at..];
        let (put, used) = if rest.starts_with("{name:?}") {
            (format!("{name:?}"), "{name:?}".len())
        } else if rest.starts_with("{name}") {
            (name.to_owned(), "{name}".len())
        } else if rest.starts_with("{legal}") {
            (legal.to_owned(), "{legal}".len())
        } else {
            ("{".to_owned(), 1)
        };
        out.push_str(&put);
        rest = &rest[used..];
    }
    out.push_str(rest);
    out
}

impl fmt::Display for Refusal {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Refusal::UnknownName {
                template,
                name,
                legal,
                list,
            } => f.write_str(&fill(template, name, &list.render(legal))),
            Refusal::Option { option, rule } => write!(f, "{option} {rule}"),
            Refusal::Dtype { what, dtype } => write!(f, "{what} is not served for {dtype} maps"),
            Refusal::NotPorted { class, text } => write!(
                f,
                "plane {class}: {text}; see the port table in native/README.md."
            ),
            Refusal::NoScope { op } => write!(
                f,
                "{op} draws random parameters and no spectramr.data.plane.draw_scope is active; \
                 the plane never draws from an unseeded or global generator. Open \
                 draw_scope(sample, pass_index=..., seed=...) around the call (the loader opens \
                 one per sample)."
            ),
            Refusal::NoSeed { op } => write!(
                f,
                "{op} draws random parameters, the draw scope gives no seed and no SeedPlan is \
                 installed (seed_and_check_health installs one per run)"
            ),
            Refusal::Shape { what, got, want } => {
                write!(f, "{what} has shape {got:?}, the result is {want:?}")
            }
            Refusal::NeedsPython { kind } => {
                write!(f, "{kind}: its Python inputs were not given to the stage")
            }
            Refusal::Replay(fault) => fault.fmt(f),
            Refusal::Owner { text, .. } => f.write_str(text),
        }
    }
}

impl From<Refusal> for Error {
    fn from(r: Refusal) -> Error {
        r.class().error(r.to_string())
    }
}

/// One refusal of every variant (an `Owner` per class), by name: what the binding's mapper test
/// raises and reads back.
pub fn samples() -> Vec<(String, Refusal)> {
    let classes = [
        Class::Io,
        Class::Value,
        Class::Index,
        Class::Key,
        Class::Type,
        Class::NotImplemented,
        Class::Runtime,
        Class::Overflow,
        Class::Memory,
    ];
    let mut all = vec![
        (
            "UnknownName".to_owned(),
            Refusal::unknown("{name:?} not in {legal}", "x", &["a", "b"], List::Brackets),
        ),
        (
            "Option".to_owned(),
            Refusal::Option {
                option: "sigma".into(),
                rule: "must be a finite number > 0, got -1.0".into(),
            },
        ),
        (
            "Dtype".to_owned(),
            Refusal::Dtype {
                what: "abs".into(),
                dtype: "bfloat16".into(),
            },
        ),
        (
            "NotPorted".to_owned(),
            Refusal::not_ported("Cine", "cine.py", "an x"),
        ),
        (
            "NoScope".to_owned(),
            Refusal::NoScope { op: "Noise".into() },
        ),
        ("NoSeed".to_owned(), Refusal::NoSeed { op: "Noise".into() }),
        (
            "NeedsPython".to_owned(),
            Refusal::NeedsPython {
                kind: "RandomGhosting".into(),
            },
        ),
        (
            "Shape".to_owned(),
            Refusal::Shape {
                what: "out".into(),
                got: vec![2, 3],
                want: vec![3, 2],
            },
        ),
        (
            "Replay".to_owned(),
            Refusal::Replay(ReplayFault::Duplicate {
                op: "Noise".into(),
                role: "sigma".into(),
            }),
        ),
    ];
    all.extend(classes.iter().map(|&c| {
        (
            format!("Owner:{}", c.exception()),
            Refusal::owner(c, "owner text"),
        )
    }));
    all
}

#[cfg(test)]
#[path = "refusal_tests.rs"]
mod tests;
