//! `AcquiredMeasurement`'s device body (`acquired.cu`): one pass reads the k-space, writes both
//! copies and raises the line flags of both in-plane axes; the mask and the per-item status
//! follow from the flags. Workspace: the two flag tables, `u32` per (item, slice, line).

use super::{Buffers, Dev, SizeCtx, aligned, u};
use crate::backend::cuda::runtime::rt::Arg;
use crate::core::dtype::DType;
use crate::core::error::Result;
use crate::transforms::device::acquired::{SWAPPED_FIRST, SWAPPED_LAST};
use crate::transforms::device::{self, Call, Plan};

struct Dims {
    b: usize,
    cc: usize,
    n1: usize,
    n2: usize,
    d: usize,
    real: bool,
    f64: bool,
    pe_last: bool,
}

fn dims(p: &Plan, call: &Call) -> Result<Dims> {
    let x = device::input(call, &p.reads[0])?;
    let [b, c, n1, n2, d] = device::image5(call.name, &p.reads[0], x)?;
    let real = !x.dtype.is_complex();
    Ok(Dims {
        b,
        cc: if real { c / 2 } else { c },
        n1,
        n2,
        d,
        real,
        f64: matches!(x.dtype, DType::F64 | DType::C128),
        pe_last: p.params[0] != 0.0,
    })
}

fn flags(g: &Dims) -> (usize, usize) {
    let (npe, nro) = if g.pe_last {
        (g.n2, g.n1)
    } else {
        (g.n1, g.n2)
    };
    (aligned(4 * g.b * g.d * npe), aligned(4 * g.b * g.d * nro))
}

pub(super) fn bytes(p: &Plan, call: &Call, _: &SizeCtx) -> Result<usize> {
    let g = dims(p, call)?;
    let (a, b) = flags(&g);
    Ok(a + b)
}

pub(super) fn run(dev: &Dev, p: &Plan, call: &Call, bufs: &Buffers) -> Result<()> {
    let g = dims(p, call)?;
    let (pe_bytes, ro_bytes) = flags(&g);
    let (fpe, fro) = (dev.at(0), dev.at(pe_bytes));
    dev.l.zero(fpe, pe_bytes + ro_bytes)?;
    let (x, [a, m, mask]) = (
        bufs.inputs[0],
        [bufs.outputs[0], bufs.outputs[1], bufs.outputs[2]],
    );
    let n = g.b * g.cc * g.n1 * g.n2 * g.d;
    let pl = u(usize::from(g.pe_last));
    let mut args = [
        Arg::P(x),
        Arg::P(a),
        Arg::P(m),
        Arg::P(fpe),
        Arg::P(fro),
        Arg::L(n as u64),
        u(g.cc),
        u(g.n1),
        u(g.n2),
        u(g.d),
        u(usize::from(g.real)),
        pl,
    ];
    let scan = if g.f64 { "am_scan_f64" } else { "am_scan_f32" };
    dev.run(scan, n, &mut args)?;
    let nm = g.b * g.n1 * g.n2 * g.d;
    let mut args = [
        Arg::P(fpe),
        Arg::P(mask),
        Arg::L(nm as u64),
        u(g.n1),
        u(g.n2),
        u(g.d),
        pl,
    ];
    dev.run("am_mask", nm, &mut args)?;
    let (npe, nro) = if g.pe_last {
        (g.n2, g.n1)
    } else {
        (g.n1, g.n2)
    };
    let swapped = if g.pe_last {
        SWAPPED_LAST
    } else {
        SWAPPED_FIRST
    };
    let mut args = [
        Arg::P(fpe),
        Arg::P(fro),
        Arg::P(bufs.status),
        u(g.b),
        u(g.d),
        u(npe),
        u(nro),
        Arg::U(swapped as u32),
    ];
    dev.run("am_status", g.b, &mut args)
}
