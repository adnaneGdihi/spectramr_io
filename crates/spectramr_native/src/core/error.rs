//! The one error type of the readers. Each variant names the Python exception the binding layer
//! raises, so a format decides the class here and the binding never guesses it.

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
}

pub type Result<T> = std::result::Result<T, Error>;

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
            | Self::Overflow(m) => f.write_str(m),
        }
    }
}

impl From<std::io::Error> for Error {
    fn from(e: std::io::Error) -> Self {
        Self::Io(e.to_string())
    }
}

impl From<super::scoped_par::BadThreads> for Error {
    fn from(e: super::scoped_par::BadThreads) -> Self {
        Self::Value(e.0)
    }
}
