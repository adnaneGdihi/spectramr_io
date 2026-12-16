//! The wiring an op declaration expands to (`op.rs`): `run_as!` implements the run trait of the
//! op's domain on its struct, and `bound!` with its per-domain spellings builds the table kernel
//! (`table.rs`) that binds and runs it. Re-exported from `op`, so every path is `super::op::..!`.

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
