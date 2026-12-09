//! A degradation's options through the one option reader (V12): each op declares them as a `Spec`
//! and reads every one, once, at bind time, through `Args` into its own struct; the kernel then
//! branches on that struct, so `Args::finish` holds on every path (a θ = 0 or override branch
//! never decides what was read). The table row names the type; `bind_*` erases it.

use super::super::core::error::Result;
use super::super::core::meta::Meta;
use super::super::core::refusal::Refusal;
use super::super::sample::args::{Args, Spec};
use super::{Applied, C32, Ctx, Opt};

type Refused<T> = std::result::Result<T, Refusal>;

/// One degradation's options, read from its call.
pub(super) trait OpSpec: Sized + Send + Sync + 'static {
    const SPEC: Spec;
    fn read(a: &Args<'_>) -> Refused<Self>;
}

/// A bound op run as [`super::table::Kernel::Complex`]: on `_ensure_complex(x)` in place.
pub(super) trait ComplexRun: Send + Sync {
    fn run(&self, ctx: &Ctx, buf: &mut [C32]) -> Result<Applied>;
}

pub(super) type BindComplex = fn(&Args<'_>) -> Refused<Box<dyn ComplexRun>>;

/// A table kernel whose options are read through `Args` against its spec: the domain it runs in,
/// its type-erased bind and its spec.
#[derive(Clone, Copy)]
pub(super) enum Bound {
    /// Run as [`super::table::Kernel::Complex`].
    Complex(BindComplex, &'static Spec),
}

pub(super) fn bind_complex<O: OpSpec + ComplexRun>(a: &Args<'_>) -> Refused<Box<dyn ComplexRun>> {
    Ok(Box::new(O::read(a)?))
}

/// Binds `opts` to `spec`, reads them with `bind` and refuses any given option no read took.
pub(super) fn bind<T>(
    spec: &'static Spec,
    opts: &[(String, Opt)],
    bind: fn(&Args<'_>) -> Refused<T>,
) -> Result<T> {
    let given: Vec<(String, Meta)> = opts.iter().map(|(k, v)| (k.clone(), meta(v))).collect();
    let a = Args::new(spec, &given)?;
    let bound = bind(&a)?;
    a.finish()?;
    Ok(bound)
}

/// The call's value as the one reader takes it.
pub(super) fn meta(v: &Opt) -> Meta {
    match v {
        Opt::Num(x) => Meta::Float(*x),
        Opt::Int(i) => Meta::Int(*i),
        Opt::Bool(b) => Meta::Bool(*b),
        Opt::Str(s) => Meta::Str(s.clone()),
        Opt::Null => Meta::None,
        Opt::List(l) => Meta::Tuple(l.iter().map(meta).collect()),
    }
}

/// `$name`'s options, each checked by the read that takes it.
macro_rules! spec {
    ($name:literal, [ $( $o:literal ),* $(,)? ]) => {
        Spec {
            name: $name,
            options: &[ $( super::super::sample::args::Opt::any($o) ),* ],
        }
    };
}
pub(super) use spec;

/// The table's kernel for op type `$t` run as a complex kernel; invoked from `table.rs`.
macro_rules! complex {
    ($t:ty) => {
        Kernel::Bound(super::op::Bound::Complex(
            super::op::bind_complex::<$t>,
            &<$t as super::op::OpSpec>::SPEC,
        ))
    };
}
pub(super) use complex;
