//! The body of `ForegroundMaskExtractor` (`transforms::device::foreground`): keys and count of
//! each item's positive first-channel magnitudes, torch's 0.99 quantile by radix selection at
//! ranks taken from that count on the device, the cut, then the mask. Nothing is read back.

use super::{Buffers, Dev, SizeCtx, aligned};
use crate::backend::cuda::runtime::common::{BLOCK, u};
use crate::backend::cuda::runtime::rt::{Arg, Launch, Module};
use crate::core::dtype::DType;
use crate::core::error::{Error, Result};
use crate::kernels::select::quantile::ranks_in_f64;
use crate::transforms::device::{Call, Plan, batch, image5, input};

/// Its own module, so the subject module's kernel table does not grow with it.
pub(crate) static MODULE: Module = Module {
    name: "foreground.cu",
    source: concat!(
        include_str!("../runtime/fconst.cuh"),
        include_str!("../runtime/hypot.cu"),
        include_str!("../runtime/hypot64.cu"),
        include_str!("../runtime/select.cu"),
        include_str!("foreground.cu")
    ),
    kernels: &[
        "q_init_count",
        "q_hist",
        "q_pick",
        "fg_cut",
        "fg_keys_f4",
        "fg_mask_f4",
        "fg_keys_f8",
        "fg_mask_f8",
        "fg_keys_c8",
        "fg_mask_c8",
        "fg_keys_c16",
        "fg_mask_c16",
        "fg_keys_u1",
        "fg_mask_u1",
        "fg_keys_u2",
        "fg_mask_u2",
        "fg_keys_i2",
        "fg_mask_i2",
        "fg_keys_i4",
        "fg_mask_i4",
        "fg_keys_f2",
        "fg_mask_f2",
    ],
};

/// Byte offsets of the workspace regions for `b` items of `n` lanes.
struct Lay {
    keys: usize,
    count: usize,
    state: usize,
    hist: usize,
    weight: usize,
    cut: usize,
    end: usize,
}

fn lay(b: usize, n: usize) -> Lay {
    let keys = 0;
    let count = keys + aligned(4 * n * b);
    let state = count + aligned(4 * b);
    let hist = state + aligned(20 * b);
    let weight = hist + aligned(4 * 512 * b);
    let cut = weight + aligned(4 * b);
    Lay {
        keys,
        count,
        state,
        hist,
        weight,
        cut,
        end: cut + aligned(4 * b),
    }
}

/// `(B, first-channel lanes, lanes per item)` of the source.
fn geometry(p: &Plan, call: &Call) -> Result<(usize, usize, usize)> {
    let t = input(call, &p.reads[0])?;
    let [b, c, x, y, z] = image5(call.name, &p.reads[0], t)?;
    Ok((b, x * y * z, c * x * y * z))
}

pub(super) fn bytes(p: &Plan, call: &Call, _: &SizeCtx) -> Result<usize> {
    if p.reads.is_empty() {
        return Ok(0);
    }
    let (b, n, _) = geometry(p, call)?;
    Ok(lay(b, n).end)
}

fn tag(d: DType) -> Result<&'static str> {
    Ok(match d {
        DType::F32 => "f4",
        DType::F64 => "f8",
        DType::C64 => "c8",
        DType::C128 => "c16",
        DType::U8 => "u1",
        DType::U16 => "u2",
        DType::I16 => "i2",
        DType::I32 => "i4",
        DType::F16 => "f2",
        d => return Err(Error::Type(format!("ForegroundMaskExtractor of {d:?}"))),
    })
}

pub(super) fn run(dev: &Dev, p: &Plan, call: &Call, bufs: &Buffers) -> Result<()> {
    if p.reads.is_empty() {
        return Ok(());
    }
    let _ = batch(call)?;
    let (b, n, stride) = geometry(p, call)?;
    let name = tag(input(call, &p.reads[0])?.dtype)?;
    let n32 = u32::try_from(n)
        .map_err(|_| Error::Unsupported(format!("a selection over {n} keys exceeds 2^32")))?;
    let z = lay(b, n);
    let at = |o: usize| Arg::P(dev.at(o));
    let l = Launch::new(&MODULE, dev.ordinal, dev.l.stream())?;
    let run = |k: &str, n: usize, a: &mut [Arg]| {
        let blocks = u32::try_from(n.div_ceil(BLOCK as usize))
            .map_err(|_| Error::Unsupported(format!("{n} threads exceed one launch")))?;
        l.run(k, (blocks.max(1), 1), BLOCK, a)
    };
    let grid = (
        u32::try_from(n.div_ceil(BLOCK as usize))
            .map_err(|_| Error::Unsupported(format!("{n} lanes exceed one launch")))?,
        b as u32,
    );
    let (x, out) = (bufs.inputs[0], bufs.outputs[0]);
    l.zero(dev.at(z.count), 4 * b)?;
    let mut a = [
        Arg::P(x),
        Arg::L(n as u64),
        Arg::L(stride as u64),
        at(z.keys),
        at(z.count),
    ];
    l.run(&format!("fg_keys_{name}"), grid, BLOCK, &mut a)?;
    let mut a = [
        at(z.state),
        at(z.hist),
        at(z.weight),
        at(z.count),
        u(b),
        Arg::F(0.99f32),
        Arg::U(ranks_in_f64()?.into()),
    ];
    run("q_init_count", 512 * b, &mut a)?;
    let blocks = n.div_ceil(BLOCK as usize * 8).clamp(1, 120) as u32;
    for shift in [24u32, 16, 8, 0] {
        let mut a = [
            at(z.keys),
            Arg::U(n32),
            Arg::U(shift),
            at(z.state),
            at(z.hist),
        ];
        l.run("q_hist", (blocks, b as u32), BLOCK, &mut a)?;
        let mut a = [at(z.hist), at(z.state), u(b), Arg::U(shift)];
        run("q_pick", 2 * b, &mut a)?;
    }
    let mut a = [
        at(z.state),
        at(z.weight),
        at(z.count),
        u(b),
        Arg::F(p.params[0] as f32),
        at(z.cut),
    ];
    run("fg_cut", b, &mut a)?;
    let mut a = [
        Arg::P(x),
        Arg::P(out),
        Arg::L(n as u64),
        Arg::L(stride as u64),
        at(z.cut),
    ];
    l.run(&format!("fg_mask_{name}"), grid, BLOCK, &mut a)
}
