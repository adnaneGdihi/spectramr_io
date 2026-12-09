//! A degradation's options through the one option reader (V12): each op declares them as a `Spec`
//! and reads every one, once, at bind time, through `Args` into its own struct; the kernel then
//! branches on that struct, so `Args::finish` holds on every path (a θ = 0 or override branch
//! never decides what was read). The table row names the type and its domain; `bind_*` erases it.
// Domains without a bound op yet; the allowance goes with `Ctx::opt*`.
#![allow(dead_code, unused_macros, unused_imports)]

use super::super::core::error::Result;
use super::super::core::meta::Meta;
use super::super::core::refusal::Refusal;
pub(super) use super::super::sample::args::{Args, Spec};
use super::domain;
use super::{Applied, C32, Ctx, Data, DataMut, Opt};

pub(super) type Refused<T> = std::result::Result<T, Refusal>;

/// One degradation's options, read from its call.
pub(super) trait OpSpec: Sized + Send + Sync + 'static {
    const SPEC: Spec;
    fn read(a: &Args<'_>) -> Refused<Self>;
}

/// Run on `_ensure_complex(x)` in place; a real input gets `|y|` back.
pub(super) trait ComplexRun: Send + Sync {
    fn run(&self, ctx: &Ctx, buf: &mut [C32]) -> Result<Applied>;
}

/// Run on the magnitude; a complex input gets its phase back.
pub(super) trait MagRun: Send + Sync {
    fn run(&self, ctx: &Ctx, buf: &mut [f32]) -> Result<Applied>;
}

/// Run on `x` in its own dtype, in place.
pub(super) trait CoreRun: Send + Sync {
    fn run(&self, ctx: &Ctx, out: DataMut) -> Result<()>;
}

/// As [`CoreRun`], reading `x` and writing `out` in one pass (`Identity`: `out = x`).
pub(super) trait CoreGatherRun: Send + Sync {
    fn run(&self, ctx: &Ctx, x: Data, out: DataMut) -> Result<Applied>;
}

/// As [`ComplexRun`], reading `_ensure_complex(x)` and writing `out`.
pub(super) trait GatherRun: Send + Sync {
    fn run(&self, ctx: &Ctx, x: &[C32], out: &mut [C32]) -> Result<Applied>;
}

type Bind<T> = fn(&Args<'_>) -> Refused<Box<T>>;

/// A table kernel whose options are read through `Args` against its spec: the domain it runs in,
/// its type-erased bind and its spec.
#[derive(Clone, Copy)]
pub(super) enum Bound {
    Complex(Bind<dyn ComplexRun>, &'static Spec),
    Magnitude(Bind<dyn MagRun>, &'static Spec),
    Core(Bind<dyn CoreRun>, &'static Spec),
    CoreGather(Bind<dyn CoreGatherRun>, &'static Spec),
    Gather(Bind<dyn GatherRun>, &'static Spec),
}

impl Bound {
    pub(super) fn spec(self) -> &'static Spec {
        match self {
            Bound::Complex(_, s)
            | Bound::Magnitude(_, s)
            | Bound::Core(_, s)
            | Bound::CoreGather(_, s)
            | Bound::Gather(_, s) => s,
        }
    }

    /// Reads `opts` into the op's struct, then runs it in its domain.
    pub(super) fn apply(
        self,
        ctx: &Ctx,
        opts: &[(String, Opt)],
        x: Data,
        out: DataMut,
    ) -> Result<()> {
        match self {
            Bound::Complex(b, s) => {
                let k = bind(s, opts, b)?;
                domain::run_complex(ctx, |c, buf| k.run(c, buf), x, out)
            }
            Bound::Magnitude(b, s) => {
                let k = bind(s, opts, b)?;
                domain::run_magnitude(ctx, |c, buf| k.run(c, buf), x, out)
            }
            Bound::Core(b, s) => {
                let k = bind(s, opts, b)?;
                domain::run_core(ctx, |c, o| k.run(c, o), x, out)
            }
            Bound::CoreGather(b, s) => {
                let k = bind(s, opts, b)?;
                domain::run_core_gather(ctx, |c, x, o| k.run(c, x, o), x, out)
            }
            Bound::Gather(b, s) => {
                let k = bind(s, opts, b)?;
                domain::run_gather(ctx, |c, x, o| k.run(c, x, o), x, out)
            }
        }
    }
}

pub(super) fn bind_complex<O: OpSpec + ComplexRun>(a: &Args<'_>) -> Refused<Box<dyn ComplexRun>> {
    Ok(Box::new(O::read(a)?))
}

pub(super) fn bind_mag<O: OpSpec + MagRun>(a: &Args<'_>) -> Refused<Box<dyn MagRun>> {
    Ok(Box::new(O::read(a)?))
}

pub(super) fn bind_core<O: OpSpec + CoreRun>(a: &Args<'_>) -> Refused<Box<dyn CoreRun>> {
    Ok(Box::new(O::read(a)?))
}

pub(super) fn bind_core_gather<O: OpSpec + CoreGatherRun>(
    a: &Args<'_>,
) -> Refused<Box<dyn CoreGatherRun>> {
    Ok(Box::new(O::read(a)?))
}

pub(super) fn bind_gather<O: OpSpec + GatherRun>(a: &Args<'_>) -> Refused<Box<dyn GatherRun>> {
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
    ($name:literal, [ $( $o:expr ),* $(,)? ]) => {
        super::op::Spec {
            name: $name,
            options: &[ $( super::super::sample::args::Opt::any($o) ),* ],
        }
    };
}
pub(super) use spec;

/// An op `$t` whose options are all numbers with the owner's defaults (one `f64` field each,
/// named as the option), run in domain `$dom` by `$f(&self, ..)`.
macro_rules! numbers {
    ($dom:ident $t:ident = $name:literal by $f:path { $( $o:ident = $d:expr ),* $(,)? }) => {
        #[allow(non_snake_case)]
        pub(super) struct $t {
            $( pub(super) $o: f64 ),*
        }

        impl super::op::OpSpec for $t {
            const SPEC: super::op::Spec = super::op::spec!($name, [ $( stringify!($o) ),* ]);

            fn read(_a: &super::op::Args<'_>) -> super::op::Refused<Self> {
                Ok($t { $( $o: _a.opt(stringify!($o), $d)? ),* })
            }
        }

        super::op::run_as!($dom $t by $f);
    };
}
pub(super) use numbers;

/// A read's value as the op's struct holds it (`&str` owned, everything else as read).
pub(super) trait Own<T> {
    fn own(self) -> T;
}

impl<T> Own<T> for T {
    fn own(self) -> T {
        self
    }
}

impl Own<String> for &str {
    fn own(self) -> String {
        self.to_owned()
    }
}

/// An op `$t` whose options are read as declared (`name: Type = read(args..)`, `read` one of the
/// `op_read.rs` reads on `Args`), run in domain `$dom` by `$f(&self, ..)`.
macro_rules! opts {
    ($dom:ident $t:ident = $name:literal by $f:path {
        $( $o:ident : $ty:ty = $read:ident ( $( $arg:expr ),* ) ),* $(,)?
    }) => {
        #[allow(non_snake_case)]
        pub(super) struct $t {
            $( pub(super) $o: $ty ),*
        }

        impl super::op::OpSpec for $t {
            const SPEC: super::op::Spec = super::op::spec!($name, [ $( stringify!($o) ),* ]);

            fn read(a: &super::op::Args<'_>) -> super::op::Refused<Self> {
                use super::op::Own;
                Ok($t { $( $o: a.$read(stringify!($o) $(, $arg)*)?.own() ),* })
            }
        }

        super::op::run_as!($dom $t by $f);
    };
}
pub(super) use opts;

/// The run trait of domain `$dom` for `$t`, calling `$f(&self, ctx, ..)`.
macro_rules! run_as {
    (Complex $t:ident by $f:path) => {
        impl super::op::ComplexRun for $t {
            fn run(
                &self,
                ctx: &super::Ctx,
                buf: &mut [super::C32],
            ) -> super::super::core::error::Result<super::Applied> {
                $f(self, ctx, buf)
            }
        }
    };
    (Magnitude $t:ident by $f:path) => {
        impl super::op::MagRun for $t {
            fn run(
                &self,
                ctx: &super::Ctx,
                buf: &mut [f32],
            ) -> super::super::core::error::Result<super::Applied> {
                $f(self, ctx, buf)
            }
        }
    };
    (Core $t:ident by $f:path) => {
        impl super::op::CoreRun for $t {
            fn run(
                &self,
                ctx: &super::Ctx,
                out: super::DataMut,
            ) -> super::super::core::error::Result<()> {
                $f(self, ctx, out)
            }
        }
    };
    (CoreGather $t:ident by $f:path) => {
        impl super::op::CoreGatherRun for $t {
            fn run(
                &self,
                ctx: &super::Ctx,
                x: super::Data,
                out: super::DataMut,
            ) -> super::super::core::error::Result<super::Applied> {
                $f(self, ctx, x, out)
            }
        }
    };
    (Gather $t:ident by $f:path) => {
        impl super::op::GatherRun for $t {
            fn run(
                &self,
                ctx: &super::Ctx,
                x: &[super::C32],
                out: &mut [super::C32],
            ) -> super::super::core::error::Result<super::Applied> {
                $f(self, ctx, x, out)
            }
        }
    };
}
pub(super) use run_as;

/// The table's kernel for op type `$t` run in domain `$v` (bound by `$f`); invoked from `table.rs`
/// through the per-domain macros below.
macro_rules! bound {
    ($v:ident, $f:ident, $t:ty) => {
        Kernel::Bound(super::op::Bound::$v(
            super::op::$f::<$t>,
            &<$t as super::op::OpSpec>::SPEC,
        ))
    };
}
pub(super) use bound;

macro_rules! complex {
    ($t:ty) => {
        super::op::bound!(Complex, bind_complex, $t)
    };
}
pub(super) use complex;

macro_rules! mag {
    ($t:ty) => {
        super::op::bound!(Magnitude, bind_mag, $t)
    };
}
pub(super) use mag;

macro_rules! core_op {
    ($t:ty) => {
        super::op::bound!(Core, bind_core, $t)
    };
}
pub(super) use core_op;

macro_rules! core_gather {
    ($t:ty) => {
        super::op::bound!(CoreGather, bind_core_gather, $t)
    };
}
pub(super) use core_gather;

macro_rules! gather {
    ($t:ty) => {
        super::op::bound!(Gather, bind_gather, $t)
    };
}
pub(super) use gather;
