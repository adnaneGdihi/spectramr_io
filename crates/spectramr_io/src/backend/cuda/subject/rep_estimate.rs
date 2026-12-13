//! The body of `RepetitionRegister`'s device estimate (`rep_estimate.cu`): per estimated group,
//! the cross-power, the coarse surface through one batched inverse cuFFT, the refinement, and the
//! ramp shifts written into the plan's table region, all on the stream.

use super::{Buffers, Dev, aligned};
use crate::backend::cuda::runtime::plan::{self, Precision};
use crate::backend::cuda::runtime::rt::Arg;
use crate::core::error::{Error, Result};

const BLOCK: u32 = 256;
const R: usize = 75;

/// One estimated group: `[read, n, window read (-1: the stack), source slices, first slice,
/// window slices, c, h, w, table at]` and each item's anchor.
pub(super) struct Est {
    pub v: [f64; 10],
    pub anchors: Vec<f64>,
}

/// The groups after the moves in `params`, `b` items each.
pub(super) fn parse(params: &[f64], at: usize, b: usize) -> Result<Vec<Est>> {
    let bad = || Error::Value("malformed RepetitionRegister estimate".into());
    let count = *params.get(at).ok_or_else(bad)? as usize;
    let mut k = at + 1;
    let mut out = Vec::with_capacity(count);
    for _ in 0..count {
        let v: [f64; 10] = params
            .get(k..k + 10)
            .ok_or_else(bad)?
            .try_into()
            .map_err(|_| bad())?;
        let anchors = params.get(k + 10..k + 10 + b).ok_or_else(bad)?.to_vec();
        out.push(Est { v, anchors });
        k += 10 + b;
    }
    Ok(out)
}

/// Region offsets `[cp, z, surf, idx, ey, ex, tmp, fine, idx2, anchors, work]` and the total.
fn layout(e: &Est, b: usize, ordinal: i32) -> Result<([usize; 11], usize, usize)> {
    let u = |i: usize| e.v[i] as usize;
    let (n, c, h, w) = (u(1), u(6), u(7), u(8));
    let p = b * (n - 1);
    let planes = p * c;
    let sizes = [
        planes * h * w * 16,
        planes * h * w * 8,
        p * h * w * 4,
        p * 8,
        p * R * h * 16,
        p * R * w * 16,
        planes * R * w * 16,
        p * R * R * 8,
        p * 8,
        b * 8,
    ];
    let work = plan::work_bytes_at(ordinal, &[h, w], planes, Precision::C64)?;
    let mut off = [0; 11];
    let mut at = 0;
    for (o, s) in off.iter_mut().zip(sizes) {
        *o = at;
        at += aligned(s);
    }
    off[10] = at;
    Ok((off, at + aligned(work), work))
}

pub(super) fn bytes(ests: &[Est], b: usize, ordinal: i32) -> Result<usize> {
    ests.iter()
        .try_fold(0, |m, e| Ok(m.max(layout(e, b, ordinal)?.1)))
}

fn grid(n: usize) -> Result<(u32, u32)> {
    u32::try_from(n.div_ceil(BLOCK as usize))
        .map(|x| (x, 1))
        .map_err(|_| Error::Unsupported(format!("{n} threads in one launch")))
}

/// Every group's shifts into the table region at `table` (the plan's uploaded tables), using the
/// workspace from `base`.
pub(super) fn run(
    dev: &Dev,
    ests: &[Est],
    bufs: &Buffers,
    (b, f64_, table, base): (usize, bool, u64, u64),
) -> Result<()> {
    for e in ests {
        let u = |i: usize| e.v[i] as usize;
        let (read, n, win, s_src, lo, sw, c, h, w, at) =
            (u(0), u(1), e.v[2], u(3), u(4), u(5), u(6), u(7), u(8), u(9));
        let (off, _, work) = layout(e, b, dev.ordinal)?;
        let r = |i: usize| base + off[i] as u64;
        let (p, planes) = (b * (n - 1), b * (n - 1) * c);
        let src = if win < 0.0 {
            bufs.inputs[read]
        } else {
            bufs.inputs[win as usize]
        };
        let item = n * s_src * c * h * w;
        let tag = if f64_ { "d" } else { "f" };
        let total = planes * h * w;
        let mut a = [
            Arg::P(src),
            Arg::P(r(0)),
            Arg::P(r(1)),
            Arg::U(n as u32),
            Arg::L(item as u64),
            Arg::U(s_src as u32),
            Arg::U(lo as u32),
            Arg::U(sw as u32),
            Arg::U(c as u32),
            Arg::U(h as u32),
            Arg::U(w as u32),
            Arg::L(total as u64),
        ];
        dev.l
            .run(&format!("rr_cross_{tag}"), grid(total)?, BLOCK, &mut a)?;
        plan::fftn_of(
            &dev.l,
            dev.ordinal,
            &[h, w],
            planes,
            (r(1), r(1)),
            (r(10), work),
            (true, Precision::C64),
        )?;
        let scale = (1.0 / ((h * w) as f64).sqrt()) as f32;
        let total = p * h * w;
        let mut a = [
            Arg::P(r(1)),
            Arg::P(r(2)),
            Arg::U(c as u32),
            Arg::U(h as u32),
            Arg::U(w as u32),
            Arg::F(scale),
            Arg::L(total as u64),
        ];
        dev.l.run("rr_surface", grid(total)?, BLOCK, &mut a)?;
        let pb = u32::try_from(p).map_err(|_| Error::Unsupported(format!("{p} pairs")))?;
        let mut a = [Arg::P(r(2)), Arg::L((h * w) as u64), Arg::P(r(3))];
        dev.l.run("rr_argmax_f", (pb, 1), BLOCK, &mut a)?;
        let total = p * R * (h + w);
        let mut a = [
            Arg::P(r(3)),
            Arg::P(r(4)),
            Arg::P(r(5)),
            Arg::U(h as u32),
            Arg::U(w as u32),
            Arg::L(total as u64),
        ];
        dev.l.run("rr_dft", grid(total)?, BLOCK, &mut a)?;
        let total = planes * R * w;
        let mut a = [
            Arg::P(r(0)),
            Arg::P(r(4)),
            Arg::P(r(6)),
            Arg::U(c as u32),
            Arg::U(h as u32),
            Arg::U(w as u32),
            Arg::L(total as u64),
        ];
        dev.l.run("rr_tmp", grid(total)?, BLOCK, &mut a)?;
        let total = p * R * R;
        let mut a = [
            Arg::P(r(6)),
            Arg::P(r(5)),
            Arg::P(r(7)),
            Arg::U(c as u32),
            Arg::U(w as u32),
            Arg::L(total as u64),
        ];
        dev.l.run("rr_fine", grid(total)?, BLOCK, &mut a)?;
        let mut a = [Arg::P(r(7)), Arg::L((R * R) as u64), Arg::P(r(8))];
        dev.l.run("rr_argmax_d", (pb, 1), BLOCK, &mut a)?;
        dev.l.upload(r(9), &e.anchors)?;
        let mut a = [
            Arg::P(r(3)),
            Arg::P(r(8)),
            Arg::P(r(9)),
            Arg::P(table + 16 * at as u64),
            Arg::U(n as u32),
            Arg::U(h as u32),
            Arg::U(w as u32),
            Arg::U(b as u32),
        ];
        dev.l.run("rr_table", grid(b * n)?, BLOCK, &mut a)?;
    }
    Ok(())
}
