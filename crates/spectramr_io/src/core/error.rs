//! The one error type of the readers. Each variant names the Python exception the binding layer
//! raises, so a format decides the class here and the binding never guesses it.

use super::refusal::{Class, Refusal};
use std::fmt;

#[derive(Debug)]
pub enum Error {
    /// `OSError`: the file could not be read.
    Io(String),
    /// `ValueError`: the file or the request is malformed.
    Value(String),
    /// `IndexError`: the selection lies outside the array.
    Index(String),
    /// `KeyError`: no member of that name.
    Key(String),
    /// `TypeError`: an argument of the wrong kind.
    Type(String),
    /// `NotImplementedError` naming the feature this reader refuses instead of approximating.
    Unsupported(String),
    /// `RuntimeError`: the inputs are each valid but disagree (a subject's images).
    Runtime(String),
    /// `OverflowError`: a value numpy refuses to hold in a dtype (NEP 50's Python-int bounds).
    Overflow(String),
    /// `_SkipSampleError`: one item's group cannot be read; a substituting split serves the next.
    Skip(String),
    /// `NativeMklUnavailable` (a `RuntimeError`): the `mkl` build cannot open MKL or pin its
    /// settings. Never answered by the hand-written kernel instead.
    MklUnavailable(String),
    /// `MemoryError`: an option asks for more memory than can be reserved (`kernels::alloc`).
    Memory(String),
}

pub type Result<T> = std::result::Result<T, Error>;

impl Error {
    /// The refusal class of this error; one with no `Class` (`Skip`, `MklUnavailable`) is `Runtime`.
    pub fn class(&self) -> Class {
        match self {
            Error::Io(_) => Class::Io,
            Error::Value(_) => Class::Value,
            Error::Index(_) => Class::Index,
            Error::Key(_) => Class::Key,
            Error::Type(_) => Class::Type,
            Error::Unsupported(_) => Class::NotImplemented,
            Error::Overflow(_) => Class::Overflow,
            Error::Memory(_) => Class::Memory,
            Error::Runtime(_) | Error::Skip(_) | Error::MklUnavailable(_) => Class::Runtime,
        }
    }
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(m)
            | Self::Value(m)
            | Self::Index(m)
            | Self::Key(m)
            | Self::Type(m)
            | Self::Unsupported(m)
            | Self::Runtime(m)
            | Self::Overflow(m)
            | Self::Skip(m)
            | Self::MklUnavailable(m)
            | Self::Memory(m) => f.write_str(m),
        }
    }
}

impl From<std::io::Error> for Error {
    fn from(e: std::io::Error) -> Self {
        Self::Io(e.to_string())
    }
}

/// The owners' `positive(name, value)`: `value` when finite and > 0, else their message.
pub fn positive(name: &str, v: f64) -> Result<f64> {
    if v.is_finite() && v > 0.0 {
        Ok(v)
    } else {
        Err(Refusal::Option {
            option: name.to_owned(),
            rule: format!("must be a finite number > 0, got {v:?}"),
        }
        .into())
    }
}

impl From<super::scoped_par::BadThreads> for Error {
    fn from(e: super::scoped_par::BadThreads) -> Self {
        Self::Value(e.0)
    }
}
