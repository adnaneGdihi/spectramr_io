//! The body of `CoilCombineTransform` (`transforms::device::combine`, chain mount): per read the
//! shifted gather, one batched inverse cuFFT, the image-domain combination, one batched forward
//! cuFFT and the centred scatter (`rss_image` stops in the image domain). Workspace: the coil
//! images and the combined planes (complex64, sized for the largest read) and the cuFFT work area.

use super::super::{Buffers, Dev, SizeCtx, aligned};
use super::{Coils, u};
use crate::backend::cuda::runtime::plan::{self, Precision, work_bytes_at};
use crate::backend::cuda::runtime::rt::Arg;
use crate::coils::combine::SENSE_MIN_SUPPORT_FRAC;
use crate::core::dtype::DType;
use crate::core::error::Result;
use crate::transforms::device::coil_head::HEAD;
use crate::transforms::device::coil_head_pr::HEAD_PR;
use crate::transforms::device::{Call, Plan, batch, image5, input};

use crate::backend::cuda::runtime::common::BLOCK;

/// `CB_FLOOR_THREADS` of `combine.cu`.
pub(super) const FLOOR_THREADS: u32 = 256;

struct Read {
    kind: u32,
    c: usize,
    hw: (usize, usize),
    d: usize,
    d_out: usize,
}

fn kind(d: DType, pairs: bool) -> u32 {
    match (d, pairs) {
        (DType::C64, _) => 0,
        (DType::C128, _) => 1,
        (DType::F32, _) => 2,
        _ => 3,
    }
}

fn reads(p: &Plan, call: &Call) -> Result<Vec<Read>> {
    let n = p.outputs.len();
    (0..n)
        .map(|j| {
            let t = input(call, &p.reads[j])?;
            let [_, _, h, w, d] = image5(call.name, &p.reads[j], t)?;
            let q = &p.params[4 + 3 * j..7 + 3 * j];
            Ok(Read {
                kind: kind(t.dtype, q[1] == 1.0),
                c: q[0] as usize,
                hw: (h, w),
                d,
                d_out: q[2] as usize,
            })
        })
        .collect()
}

/// `[images, planes, fft work, sense floors]` byte sizes.
fn sizes(rs: &[Read], b: usize, ordinal: i32) -> Result<[usize; 4]> {
    let (mut z, mut f, mut w, mut fl) = (0, 0, 0, 0);
    for r in rs {
        let hw = r.hw.0 * r.hw.1;
        z = z.max(b * r.c * r.d * hw * 8);
        f = f.max(b * r.d_out * hw * 8);
        fl = fl.max(b * r.d_out * 4);
        let dims = [r.hw.0, r.hw.1];
        w = w.max(work_bytes_at(
            ordinal,
            &dims,
            b * r.c * r.d,
            Precision::C64,
        )?);
        w = w.max(work_bytes_at(ordinal, &dims, b * r.d_out, Precision::C64)?);
    }
    Ok([aligned(z), aligned(f), aligned(w), aligned(fl)])
}

pub(in super::super) fn bytes(p: &Plan, call: &Call, ctx: &SizeCtx) -> Result<usize> {
    if p.params.first() == Some(&HEAD) {
        return super::head::bytes(p, call, ctx.ordinal);
    }
    if p.params.first() == Some(&HEAD_PR) {
        return super::head_pr::bytes(p, call, ctx.ordinal);
    }
    Ok(sizes(&reads(p, call)?, batch(call)?, ctx.ordinal)?
        .iter()
        .sum())
}

pub(in super::super) fn run(dev: &Dev, p: &Plan, call: &Call, bufs: &Buffers) -> Result<()> {
    if p.params.first() == Some(&HEAD) {
        return super::head::run(dev, p, call, bufs);
    }
    if p.params.first() == Some(&HEAD_PR) {
        return super::head_pr::run(dev, p, call, bufs);
    }
    let co = Coils::new(dev)?;
    let b = batch(call)?;
    let rs = reads(p, call)?;
    let [sz, sf, sw, _] = sizes(&rs, b, dev.ordinal)?;
    let (z, f, work) = (dev.at(0), dev.at(sz), (dev.at(sz + sf), sw));
    let floors = dev.at(sz + sf + sw);
    let (method, groups, maps) = (p.params[0] as u32, p.params[1] as usize, p.params[3]);
    let (mp, mk) = if maps >= 0.0 {
        let m = input(call, &p.reads[maps as usize])?;
        (
            bufs.inputs[maps as usize],
            kind(m.dtype, !m.dtype.is_complex()),
        )
    } else {
        (0, 0)
    };
    for (j, r) in rs.iter().enumerate() {
        let (h, w) = r.hw;
        let hw = h * w;
        let s = (1.0 / (hw as f64).sqrt()) as f32;
        let n = b * r.c * r.d * hw;
        let mut a = [
            Arg::P(bufs.inputs[j]),
            Arg::U(r.kind),
            Arg::P(z),
            u(b),
            u(r.c),
            u(h),
            u(w),
            u(r.d),
        ];
        co.run("cb_gather", n, BLOCK, &mut a)?;
        plan::fftn(
            &co.l,
            dev.ordinal,
            &[h, w],
            b * r.c * r.d,
            (z, z),
            work,
            true,
        )?;
        if method == 1 {
            let mut a = [
                Arg::P(z),
                Arg::P(bufs.outputs[j]),
                u(b),
                u(r.c),
                u(groups),
                u(h),
                u(w),
                u(r.d),
                Arg::F(s),
            ];
            co.run("cb_rss_image", b * groups * hw * r.d, BLOCK, &mut a)?;
            continue;
        }
        if method == 3 && b * r.d_out > 0 {
            let mut a = [
                Arg::P(mp),
                Arg::U(mk),
                Arg::P(floors),
                u(r.c),
                u(h),
                u(w),
                u(r.d),
                u(r.d_out),
                Arg::F(SENSE_MIN_SUPPORT_FRAC as f32),
            ];
            let n = b * r.d_out * FLOOR_THREADS as usize;
            co.run("cb_sense_floor", n, FLOOR_THREADS, &mut a)?;
        }
        let pair = u32::from(method == 0 && r.d_out != r.d);
        let mut a = [
            Arg::P(z),
            Arg::P(f),
            Arg::U(method),
            Arg::U(pair),
            Arg::P(mp),
            Arg::U(mk),
            Arg::P(floors),
            Arg::U(1),
            u(b),
            u(r.c),
            u(h),
            u(w),
            u(r.d),
            u(r.d_out),
            Arg::F(s),
        ];
        co.run("cb_combine", b * r.d_out * hw, BLOCK, &mut a)?;
        plan::fftn(
            &co.l,
            dev.ordinal,
            &[h, w],
            b * r.d_out,
            (f, f),
            work,
            false,
        )?;
        let mut a = [
            Arg::P(f),
            Arg::P(bufs.outputs[j]),
            u(b),
            u(h),
            u(w),
            u(r.d_out),
            Arg::F(s),
        ];
        co.run("cb_scatter", b * r.d_out * hw, BLOCK, &mut a)?;
    }
    Ok(())
}
