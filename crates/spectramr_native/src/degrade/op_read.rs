//! The degradations' reads on the one option reader: the owners' rules (a `bool` is an `int`, a
//! `None` is the default where the owner says so) and their refusal texts, kept byte-identical to
//! the retired per-kernel reader (`option "k" must be ..., got Num(1.0)`). Each read marks its
//! option read, so `Args::finish` refuses a given option no `OpSpec::read` took.
// Kernels move onto these reads one file per commit; the allowance goes with `Ctx::opt*`.
#![allow(dead_code)]

use super::super::core::meta::Meta;
use super::super::core::refusal::{Class, Refusal};
use super::super::sample::args::Args;

type Refused<T> = std::result::Result<T, Refusal>;

/// The refusal of `v` for option `k`, which wants `want`.
fn wrong(k: &str, want: &str, v: &Meta) -> Refusal {
    Refusal::owner(
        Class::Type,
        format!("option {k:?} must be {want}, got {}", debug(v)),
    )
}

/// The value as the retired reader's `Debug` wrote it (`Num(1.0)`, `Str("a")`, `Null`, `List([..])`).
pub(super) fn debug(v: &Meta) -> String {
    match v {
        Meta::Float(x) => format!("Num({x:?})"),
        Meta::Int(i) => format!("Int({i:?})"),
        Meta::Bool(b) => format!("Bool({b:?})"),
        Meta::Str(s) => format!("Str({s:?})"),
        Meta::None => "Null".to_owned(),
        Meta::List(l) | Meta::Tuple(l) => {
            let items: Vec<String> = l.iter().map(debug).collect();
            format!("List([{}])", items.join(", "))
        }
        Meta::Map(_) | Meta::Floats { .. } => format!("{v:?}"),
    }
}

/// Python's `repr` of the value, for messages that quote the owner's.
pub(super) fn repr(v: &Meta) -> String {
    match v {
        Meta::List(l) | Meta::Tuple(l) => {
            let items: Vec<String> = l.iter().map(repr).collect();
            format!("({})", items.join(", "))
        }
        Meta::Float(x) if x.is_finite() && x.fract() == 0.0 => format!("{x:.1}"),
        Meta::Float(x) => format!("{x}"),
        Meta::Int(i) => format!("{i}"),
        Meta::Bool(b) => (if *b { "True" } else { "False" }).to_owned(),
        Meta::Str(s) => format!("{s:?}").replace('"', "'"),
        Meta::None => "None".to_owned(),
        Meta::Map(_) | Meta::Floats { .. } => format!("{v:?}"),
    }
}

impl<'a> Args<'a> {
    /// The option `k` as given, for checks that quote the owner's `repr`.
    pub(super) fn opt_raw(&self, k: &'static str) -> Refused<Option<Meta>> {
        Ok(self.optional(k)?.cloned())
    }

    /// Whether `k` was given as a Python `bool` (refused where the owner checks for one).
    pub(super) fn is_bool(&self, k: &'static str) -> Refused<bool> {
        Ok(matches!(self.optional(k)?, Some(Meta::Bool(_))))
    }

    /// The number `k` when given; a `bool` is 0 or 1.
    pub(super) fn opt_given(&self, k: &'static str) -> Refused<Option<f64>> {
        let given = self.optional(k)?;
        self.number_or_bool(k)
            .map_err(|_| wrong(k, "a number", given.unwrap_or(&Meta::None)))
    }

    /// The number `k`, or the owner's default.
    pub(super) fn opt(&self, k: &'static str, default: f64) -> Refused<f64> {
        Ok(self.opt_given(k)?.unwrap_or(default))
    }

    /// The number `k`, `None` when absent or given as `None`.
    pub(super) fn opt_nullable(&self, k: &'static str) -> Refused<Option<f64>> {
        match self.optional(k)? {
            Some(Meta::None) => Ok(None),
            _ => self.opt_given(k),
        }
    }

    /// The number `k`, or the owner's default when absent or `None`.
    pub(super) fn opt_or_none(&self, k: &'static str, default: f64) -> Refused<f64> {
        Ok(self.opt_nullable(k)?.unwrap_or(default))
    }

    /// The Python `int` `k` (default when absent); `Err(value)` when given as anything else, for
    /// the owner's own message.
    pub(super) fn opt_int(
        &self,
        k: &'static str,
        default: i64,
    ) -> Refused<std::result::Result<i64, Meta>> {
        Ok(match self.optional(k)? {
            None => Ok(default),
            Some(Meta::Int(v)) => Ok(*v),
            Some(Meta::Bool(b)) => Ok(i64::from(*b)),
            Some(v) => Err(v.clone()),
        })
    }

    /// The string `k`, or the owner's default.
    pub(super) fn opt_str(&self, k: &'static str, default: &'a str) -> Refused<&'a str> {
        match self.optional(k)? {
            None => Ok(default),
            Some(Meta::Str(v)) => Ok(v),
            Some(v) => Err(wrong(k, "a string", v)),
        }
    }

    /// The string `k`, or the owner's default when absent or `None`.
    pub(super) fn opt_name(&self, k: &'static str, default: &'a str) -> Refused<&'a str> {
        match self.optional(k)? {
            Some(Meta::None) => Ok(default),
            _ => self.opt_str(k, default),
        }
    }

    /// The count `k` (a non-negative integer), `None` when absent or `None`.
    pub(super) fn opt_count(&self, k: &'static str) -> Refused<Option<usize>> {
        match self.optional(k)? {
            None | Some(Meta::None) => Ok(None),
            Some(Meta::Float(v)) if *v >= 0.0 && v.fract() == 0.0 => Ok(Some(*v as usize)),
            Some(Meta::Int(v)) if *v >= 0 => Ok(Some(*v as usize)),
            Some(Meta::Bool(b)) => Ok(Some(usize::from(*b))),
            Some(v) => Err(wrong(k, "a non-negative integer or None", v)),
        }
    }

    /// Python's `str` of `k` as given (`default` when absent), for messages that format the value
    /// with `{}` rather than `!r` (`nan`, `inf` as Python writes them).
    pub(super) fn shown(&self, k: &'static str, default: f64) -> Refused<String> {
        let num = |v: f64| match v {
            v if v.is_nan() => "nan".to_owned(),
            v if v.is_infinite() => (if v > 0.0 { "inf" } else { "-inf" }).to_owned(),
            v => repr(&Meta::Float(v)),
        };
        Ok(match self.optional(k)? {
            None => num(default),
            Some(Meta::Float(v)) => num(*v),
            Some(o) => repr(o),
        })
    }

    /// The number `k` (the owner's default when absent) with its [`Self::shown`] text, for checks
    /// that quote the value as given.
    pub(super) fn opt_shown(&self, k: &'static str, default: f64) -> Refused<(f64, String)> {
        Ok((self.opt(k, default)?, self.shown(k, default)?))
    }

    /// The option `k` as given with its [`Self::shown`] text, for owners that check the value
    /// themselves.
    pub(super) fn opt_raw_shown(
        &self,
        k: &'static str,
        default: f64,
    ) -> Refused<(Option<Meta>, String)> {
        Ok((self.opt_raw(k)?, self.shown(k, default)?))
    }

    /// [`Self::opt_nullable`] with the value's [`Self::shown`] text (empty when absent or `None`).
    pub(super) fn opt_nullable_shown(&self, k: &'static str) -> Refused<(Option<f64>, String)> {
        let v = self.opt_nullable(k)?;
        let shown = if v.is_some() {
            self.shown(k, 0.0)?
        } else {
            String::new()
        };
        Ok((v, shown))
    }

    /// The string `k` (the owner's default when absent), `"None"` when given as `None`.
    pub(super) fn opt_str_none(&self, k: &'static str, default: &'a str) -> Refused<&'a str> {
        match self.optional(k)? {
            Some(Meta::None) => Ok("None"),
            _ => self.opt_str(k, default),
        }
    }

    /// The number `k` (the owner's default when absent) with the value as given, for checks that
    /// tell a Python `bool` apart.
    pub(super) fn opt_with_raw(
        &self,
        k: &'static str,
        default: f64,
    ) -> Refused<(f64, Option<Meta>)> {
        Ok((self.opt(k, default)?, self.opt_raw(k)?))
    }

    /// `(override, endpoint)`: the θ-scaled `over` when given, and the θ = 1 `endpoint` (default
    /// `default`); both given with a changed endpoint raises, as `reject_override_with_endpoint`.
    pub(super) fn endpoint_override(
        &self,
        axis: &str,
        over: &'static str,
        endpoint: &'static str,
        default: f64,
    ) -> Refused<(Option<f64>, f64)> {
        let (given, value) = (self.opt_given(over)?, self.opt(endpoint, default)?);
        if given.is_some() && value != default {
            return Err(Refusal::owner(
                Class::Value,
                format!(
                    "{axis}: {over} (the theta-scaled value itself) and {endpoint}={value:?} \
                     (a non-default theta=1 endpoint) cannot be combined; pass one"
                ),
            ));
        }
        Ok((given, value))
    }
}
