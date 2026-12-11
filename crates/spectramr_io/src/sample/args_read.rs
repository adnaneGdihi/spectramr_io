//! The typed reads of `Args`: each names the option it wants and refuses a value of another
//! shape by that name; and the free readers over one `Meta` that builds share.
//! Pure Rust, no Python types. Peak memory: a read returns a view or one scalar.

use super::super::super::core::refusal::Refusal;
use super::super::subject::Meta;
use super::{Args, PerImage, Ty};

/// A 64-bit unsigned value: an int read as its two's complement (`int(v) & (2**64 - 1)`), or the
/// decimal text a shell gives for a value above `i64::MAX`.
pub fn wide_of(v: &Meta) -> Option<u64> {
    match v {
        Meta::Int(i) => Some(*i as u64),
        Meta::Str(s) => s.parse().ok(),
        _ => None,
    }
}

/// Rows of three numbers (`np.asarray(v).reshape(-1, 3)`), from a list of lists.
pub fn rows_of(v: &Meta) -> Option<Vec<[f64; 3]>> {
    match v {
        Meta::List(l) | Meta::Tuple(l) => l
            .iter()
            .map(|r| numbers_of(r).and_then(|x| <[f64; 3]>::try_from(x).ok()))
            .collect(),
        _ => None,
    }
}

/// A count, read as the owner's `int(v) as u64`.
pub fn count_of(v: &Meta) -> Option<u64> {
    match v {
        Meta::Int(i) => Some(*i as u64),
        _ => None,
    }
}

/// An int or a float.
pub fn number_of(v: &Meta) -> Option<f64> {
    match v {
        Meta::Int(i) => Some(*i as f64),
        Meta::Float(x) => Some(*x),
        _ => None,
    }
}

/// The numbers of a list, tuple or float array value.
pub fn numbers_of(v: &Meta) -> Option<Vec<f64>> {
    match v {
        Meta::List(l) | Meta::Tuple(l) => l
            .iter()
            .map(|m| match m {
                Meta::Int(i) => Some(*i as f64),
                Meta::Float(x) => Some(*x),
                _ => None,
            })
            .collect(),
        Meta::Floats { values, .. } => Some(values.clone()),
        _ => None,
    }
}

impl<'a> Args<'a> {
    pub fn text(&self, k: &'static str) -> Result<&'a str, Refusal> {
        self.typed(k, Ty::Text, |v| match v {
            Meta::Str(s) => Some(s.as_str()),
            _ => None,
        })
    }

    pub fn flag(&self, k: &'static str) -> Result<bool, Refusal> {
        self.typed(k, Ty::Bool, |v| match v {
            Meta::Bool(b) => Some(*b),
            _ => None,
        })
    }

    pub fn int(&self, k: &'static str) -> Result<i64, Refusal> {
        self.typed(k, Ty::Int, |v| match v {
            Meta::Int(i) => Some(*i),
            _ => None,
        })
    }

    pub fn number(&self, k: &'static str) -> Result<f64, Refusal> {
        self.typed(k, Ty::Number, |v| match v {
            Meta::Int(i) => Some(*i as f64),
            Meta::Float(x) => Some(*x),
            _ => None,
        })
    }

    /// The number `k` when given, a Python `bool` read as 0 or 1 (`bool` is an `int` to the
    /// degradation owners). Only the degrade specs read this; every other stage refuses a bool.
    pub fn number_or_bool(&self, k: &'static str) -> Result<Option<f64>, Refusal> {
        match self.optional(k)? {
            None => Ok(None),
            Some(Meta::Int(i)) => Ok(Some(*i as f64)),
            Some(Meta::Float(x)) => Ok(Some(*x)),
            Some(Meta::Bool(b)) => Ok(Some(f64::from(u8::from(*b)))),
            Some(v) => Err(Self::wrong(self.spec, k, v, Ty::Number)),
        }
    }

    pub fn float(&self, k: &'static str) -> Result<f64, Refusal> {
        self.typed(k, Ty::Float, |v| match v {
            Meta::Float(x) => Some(*x),
            _ => None,
        })
    }

    pub fn ints(&self, k: &'static str) -> Result<Vec<i64>, Refusal> {
        self.typed(k, Ty::Ints, |v| match v {
            Meta::List(l) | Meta::Tuple(l) => l
                .iter()
                .map(|m| match m {
                    Meta::Int(i) => Some(*i),
                    _ => None,
                })
                .collect(),
            _ => None,
        })
    }

    pub fn texts(&self, k: &'static str) -> Result<Vec<&'a str>, Refusal> {
        self.typed(k, Ty::Texts, |v| match v {
            Meta::List(l) | Meta::Tuple(l) => l
                .iter()
                .map(|m| match m {
                    Meta::Str(s) => Some(s.as_str()),
                    _ => None,
                })
                .collect(),
            _ => None,
        })
    }

    /// A value given once or as a map of image name to value, each read by `pick`; a value `pick`
    /// refuses is named with its option.
    pub fn per_image<T>(
        &self,
        k: &'static str,
        want: Ty,
        pick: impl Fn(&'a Meta) -> Option<T>,
    ) -> Result<PerImage<T>, Refusal> {
        let v = self.get(k)?;
        let bad = || Self::wrong(self.spec, k, v, want);
        match v {
            Meta::Map(m) => m
                .iter()
                .map(|(n, x)| Ok((n.clone(), pick(x).ok_or_else(bad)?)))
                .collect::<Result<_, Refusal>>()
                .map(PerImage::By),
            x => pick(x).map(PerImage::All).ok_or_else(bad),
        }
    }

    /// A list or tuple of numbers.
    pub fn numbers(&self, k: &'static str) -> Result<Vec<f64>, Refusal> {
        let v = self.get(k)?;
        numbers_of(v).ok_or_else(|| Self::wrong(self.spec, k, v, Ty::Any))
    }

    /// A pair of counts, `(low, high)`.
    pub fn count_range(&self, k: &'static str) -> Result<(u64, u64), Refusal> {
        let v = self.get(k)?;
        match v {
            Meta::List(l) | Meta::Tuple(l) if l.len() == 2 => {
                match (count_of(&l[0]), count_of(&l[1])) {
                    (Some(lo), Some(hi)) => Ok((lo, hi)),
                    _ => Err(Self::wrong(self.spec, k, v, Ty::Any)),
                }
            }
            _ => Err(Self::wrong(self.spec, k, v, Ty::Any)),
        }
    }

    /// Six numbers.
    pub fn six(&self, k: &'static str) -> Result<[f64; 6], Refusal> {
        let v = self.get(k)?;
        numbers_of(v)
            .and_then(|x| <[f64; 6]>::try_from(x).ok())
            .ok_or_else(|| Self::wrong(self.spec, k, v, Ty::Any))
    }

    /// A pair of numbers, `(low, high)`.
    pub fn range(&self, k: &'static str) -> Result<(f64, f64), Refusal> {
        let v = self.get(k)?;
        match numbers_of(v).as_deref() {
            Some(&[lo, hi]) => Ok((lo, hi)),
            _ => Err(Self::wrong(self.spec, k, v, Ty::Any)),
        }
    }

    /// A list of texts, or `None`.
    pub fn maybe_texts(&self, k: &'static str) -> Result<Option<Vec<&'a str>>, Refusal> {
        match self.get(k)? {
            Meta::None => Ok(None),
            _ => self.texts(k).map(Some),
        }
    }
}
