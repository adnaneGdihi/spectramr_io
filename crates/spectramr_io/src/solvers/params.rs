//! A method's parameters: their declarations, the groups methods share, and the values of one call.

use super::algo::stop::Rule;
use crate::core::error::{Error, Result};
use crate::core::meta::Meta;
use crate::sample::args::{Ty, unknown_option};

/// A default, in a form a `static` can hold.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Default {
    Int(i64),
    Number(f64),
    Bool(bool),
    Text(&'static str),
    None,
    /// The call must give it.
    Required,
}

/// What a value must satisfy besides its type.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Must {
    Any,
    AtLeast(f64),
    Above(f64),
    /// 0 (off), or from this up to 1.
    Tolerance(f64),
    OneOf(&'static [&'static str]),
}

#[derive(Clone, Copy, Debug)]
pub struct ParamSpec {
    pub name: &'static str,
    pub ty: Ty,
    pub default: Default,
    pub must: Must,
    pub doc: &'static str,
}

/// A whole number of at least `least`.
pub const fn int(name: &'static str, default: i64, least: f64, doc: &'static str) -> ParamSpec {
    ParamSpec {
        name,
        ty: Ty::Int,
        default: Default::Int(default),
        must: Must::AtLeast(least),
        doc,
    }
}

/// A number above 0.
pub const fn value(name: &'static str, default: Default, doc: &'static str) -> ParamSpec {
    ParamSpec {
        name,
        ty: Ty::Number,
        default,
        must: Must::Above(0.0),
        doc,
    }
}

/// The iteration count and what may end an item before it.
pub const fn stop(max_iter: i64, tol: f64, least: f64) -> [ParamSpec; 4] {
    [
        ParamSpec {
            name: "max_iter",
            ty: Ty::Int,
            default: Default::Int(max_iter),
            must: Must::AtLeast(1.0),
            doc: "Iterations at most.",
        },
        ParamSpec {
            name: "tol",
            ty: Ty::Number,
            default: Default::Number(tol),
            must: Must::Tolerance(least),
            doc: "The relative optimality residual at which an item stops; 0 runs max_iter.",
        },
        ParamSpec {
            name: "check_every",
            ty: Ty::Int,
            default: Default::Int(10),
            must: Must::AtLeast(1.0),
            doc: "Test the residual every this many iterations, and after the last.",
        },
        ParamSpec {
            name: "early_exit",
            ty: Ty::Maybe(&Ty::Bool),
            default: Default::None,
            must: Must::Any,
            doc: "Leave the loop once every item has stopped. On CUDA each test then waits for \
                  the device. None: on the host only. The result is the same either way.",
        },
    ]
}

/// [`stop`] that tests every iteration: for methods whose iterations are few and long.
pub const fn stop_each(max_iter: i64, tol: f64, least: f64) -> [ParamSpec; 4] {
    let mut p = stop(max_iter, tol, least);
    p[2].default = Default::Int(1);
    p
}

/// What a relative weight is relative to.
pub const SCALE: ParamSpec = ParamSpec {
    name: "lambda_scale",
    ty: Ty::Text,
    default: Default::Text("relative"),
    must: Must::OneOf(&["relative", "absolute"]),
    doc: "relative: the weight is a multiple of the item's own scale; absolute: as given.",
};

/// The values of one call, every declared parameter present.
#[derive(Clone, Debug, PartialEq)]
pub struct Params {
    values: Vec<(&'static str, Meta)>,
    /// The arrays the method reads in setup, on the host.
    host: Vec<(String, Vec<f32>)>,
}

impl Params {
    /// `given` over the defaults of `specs`; refuses an unknown name, a repeated one, a wrong type
    /// and a value outside its range.
    pub fn resolve<'a>(
        method: &str,
        specs: impl Iterator<Item = &'a ParamSpec>,
        given: &[(String, Meta)],
    ) -> Result<Self> {
        let specs: Vec<&ParamSpec> = specs.collect();
        for (i, (k, _)) in given.iter().enumerate() {
            if !specs.iter().any(|s| s.name == k) {
                let names: Vec<&str> = specs.iter().map(|s| s.name).collect();
                return Err(Error::Value(unknown_option(method, k, &names).to_string()));
            }
            if given[..i].iter().any(|(n, _)| n == k) {
                return Err(Error::Value(format!("{method}: {k} is given twice")));
            }
        }
        let value = |s: &ParamSpec| match given.iter().find(|(k, _)| k == s.name) {
            None if s.default == Default::Required => Err(Error::Value(format!(
                "{method}: {} is required and has no default: {}",
                s.name, s.doc
            ))),
            None => Ok((s.name, s.default.meta())),
            Some((_, v)) => s.accept(method, v).map(|()| (s.name, v.clone())),
        };
        specs
            .into_iter()
            .map(value)
            .collect::<Result<_>>()
            .map(|values| Params {
                values,
                host: vec![],
            })
    }

    pub fn iter(&self) -> impl Iterator<Item = &(&'static str, Meta)> {
        self.values.iter()
    }

    /// With the values of the call's [`on_host`](super::meta::ArraySpec::on_host) arrays.
    pub fn with_host(self, host: Vec<(String, Vec<f32>)>) -> Self {
        Params { host, ..self }
    }

    /// The values of the array `name` on the host.
    pub fn host(&self, name: &str) -> Result<&[f32]> {
        let found = self.host.iter().find(|a| a.0 == name);
        found.map(|a| &a.1[..]).ok_or_else(|| {
            Error::Runtime(format!(
                "a solver read {name:?} on the host, which the call did not bring"
            ))
        })
    }

    fn get(&self, k: &str) -> Result<&Meta> {
        (self.values.iter().find(|(n, _)| *n == k).map(|(_, v)| v)).ok_or_else(|| {
            Error::Runtime(format!("a solver read {k:?}, which it does not declare"))
        })
    }

    fn wrong<T>(k: &str, v: &Meta) -> Result<T> {
        Err(Error::Runtime(format!(
            "a solver read {k:?} = {v:?} as another type"
        )))
    }

    /// Whether the method has the parameter: what methods share may offer more than one of them has.
    pub fn declares(&self, k: &str) -> bool {
        self.values.iter().any(|(n, _)| *n == k)
    }

    pub fn number(&self, k: &str) -> Result<f64> {
        match self.get(k)? {
            Meta::Float(v) => Ok(*v),
            Meta::Int(v) => Ok(*v as f64),
            v => Self::wrong(k, v),
        }
    }

    /// A `Maybe` number.
    pub fn maybe(&self, k: &str) -> Result<Option<f64>> {
        match self.get(k)? {
            Meta::None => Ok(None),
            _ => self.number(k).map(Some),
        }
    }

    /// A `Maybe` list of ints.
    pub fn ints(&self, k: &str) -> Result<Option<Vec<i64>>> {
        let v = self.get(k)?;
        match v {
            Meta::None => Ok(None),
            Meta::List(x) | Meta::Tuple(x) => (x.iter())
                .map(|e| match e {
                    Meta::Int(i) => Ok(*i),
                    _ => Self::wrong(k, v),
                })
                .collect::<Result<_>>()
                .map(Some),
            _ => Self::wrong(k, v),
        }
    }

    /// A `Maybe` integer, exact (a seed does not survive a float64).
    pub fn integer(&self, k: &str) -> Result<Option<i64>> {
        match self.get(k)? {
            Meta::None => Ok(None),
            Meta::Int(v) => Ok(Some(*v)),
            v => Self::wrong(k, v),
        }
    }

    pub fn count(&self, k: &str) -> Result<usize> {
        match self.get(k)? {
            Meta::Int(v) if *v >= 0 => Ok(*v as usize),
            v => Self::wrong(k, v),
        }
    }

    pub fn flag(&self, k: &str) -> Result<bool> {
        match self.get(k)? {
            Meta::Bool(v) => Ok(*v),
            v => Self::wrong(k, v),
        }
    }

    pub fn text(&self, k: &str) -> Result<&str> {
        match self.get(k)? {
            Meta::Str(v) => Ok(v),
            v => Self::wrong(k, v),
        }
    }

    /// `early_exit` as given, else the backend's own choice.
    pub fn exits(&self, backend: bool) -> Result<bool> {
        match self.get("early_exit")? {
            Meta::None => Ok(backend),
            _ => self.flag("early_exit"),
        }
    }

    /// The [`stop`] group; `exits` is the backend's own choice of `early_exit`.
    pub fn rule(&self, exits: bool) -> Result<Rule> {
        Ok(Rule {
            max_iter: self.count("max_iter")?,
            tol: self.number("tol")?,
            check_every: self.count("check_every")?,
            early_exit: self.exits(exits)?,
        })
    }
}

impl Default {
    pub fn meta(self) -> Meta {
        match self {
            Default::Int(v) => Meta::Int(v),
            Default::Number(v) => Meta::Float(v),
            Default::Bool(v) => Meta::Bool(v),
            Default::Text(v) => Meta::Str(v.into()),
            Default::None | Default::Required => Meta::None,
        }
    }
}

impl ParamSpec {
    fn accept(&self, method: &str, v: &Meta) -> Result<()> {
        let bad = |want: String| {
            let k = self.name;
            Err(Error::Value(format!(
                "{method}: {k} must be {want}, got {v:?}"
            )))
        };
        if !self.ty.admits(v) {
            return bad(format!("of type {:?}", self.ty));
        }
        let number = match v {
            Meta::Int(i) => *i as f64,
            Meta::Float(f) => *f,
            _ => 0.0,
        };
        if !number.is_finite() {
            return bad("finite".into());
        }
        match (self.must, v) {
            (_, Meta::None) => Ok(()),
            (Must::AtLeast(lo), _) if number < lo => bad(format!("at least {lo}")),
            (Must::Above(lo), _) if number <= lo => bad(format!("above {lo}")),
            (Must::Tolerance(lo), _) if number != 0.0 && !(lo..1.0).contains(&number) => {
                bad(format!("0 or in [{lo}, 1)"))
            }
            (Must::OneOf(names), Meta::Str(s)) if !names.contains(&s.as_str()) => {
                bad(format!("one of {names:?}"))
            }
            _ => Ok(()),
        }
    }
}
