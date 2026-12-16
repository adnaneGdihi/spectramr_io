//! The body of `MetaTaskUndersample` (`transforms::device::meta_task`): the target a copy; the
//! input a copy, or pack, cuFFT, mask, inverse cuFFT and modulus (`fft_heads.cu`).

use super::{Buffers, Dev, SizeCtx, aligned};
use crate::backend::cuda::runtime::common::u;
use crate::backend::cuda::runtime::plan::{self, Precision};
use crate::backend::cuda::runtime::rt::Arg;
use crate::core::error::{Error, Result};
use crate::transforms::device::{Call, Plan};

fn dims(p: &Plan) -> Result<[usize; 6]> {
    let v: Vec<usize> = p.params.iter().map(|&x| x as usize).collect();
    v.try_into()
        .map_err(|_| Error::Value("malformed MetaTaskUndersample plan".into()))
}

/// `(mask bytes, grid bytes, cuFFT work bytes)`.
fn sizes(p: &Plan, ordinal: i32) -> Result<(usize, usize, usize)> {
    let [masked, wide, planes, h, w, d] = dims(p)?;
    if masked == 0 {
        return Ok((0, 0, 0));
    }
    let pr = if wide == 1 {
        Precision::C128
    } else {
        Precision::C64
    };
    let grid = planes * d * h * w * if wide == 1 { 16 } else { 8 };
    let work = plan::work_bytes_at(ordinal, &[h, w], planes * d, pr)?;
    Ok((aligned(h * w), aligned(grid), work))
}

pub(super) fn bytes(p: &Plan, _: &Call, ctx: &SizeCtx) -> Result<usize> {
    let (m, g, w) = sizes(p, ctx.ordinal)?;
    Ok(m + g + aligned(w))
}

pub(super) fn run(dev: &Dev, p: &Plan, _: &Call, bufs: &Buffers) -> Result<()> {
    let [masked, wide, planes, h, w, d] = dims(p)?;
    let n = planes * h * w * d;
    let size = if wide == 1 { 8 } else { 4 };
    let x = bufs.inputs[0];
    let copy = |o: u64| {
        let mut a = [
            Arg::P(x),
            Arg::P(o),
            u(h),
            u(w),
            u(d),
            u(0),
            u(0),
            u(h),
            u(w),
            Arg::L(n as u64),
        ];
        dev.run(&format!("fh_cut{size}"), n, &mut a)
    };
    copy(bufs.outputs[1])?;
    if masked == 0 {
        return copy(bufs.outputs[0]);
    }
    let (mb, gb, wb) = sizes(p, dev.ordinal)?;
    let (m, z, work) = (dev.at(0), dev.at(mb), (dev.at(mb + gb), wb));
    dev.l.upload(m, &p.tables)?;
    let (src, zt, pr) = if wide == 1 {
        ("f8", "c16", Precision::C128)
    } else {
        ("f4", "c8", Precision::C64)
    };
    let s = 1.0 / ((h * w) as f64).sqrt();
    let real = |v: f64| {
        if wide == 1 {
            Arg::D(v)
        } else {
            Arg::F(v as f32)
        }
    };
    dev.run(
        &format!("fh_pack_{src}"),
        n,
        &mut [Arg::P(x), Arg::P(z), u(h), u(w), u(d), Arg::L(n as u64)],
    )?;
    plan::fftn_of(
        &dev.l,
        dev.ordinal,
        &[h, w],
        planes * d,
        (z, z),
        work,
        (false, pr),
    )?;
    dev.run(
        &format!("fh_mask_{zt}"),
        n,
        &mut [Arg::P(z), Arg::P(m), u(h), u(w), real(s), Arg::L(n as u64)],
    )?;
    plan::fftn_of(
        &dev.l,
        dev.ordinal,
        &[h, w],
        planes * d,
        (z, z),
        work,
        (true, pr),
    )?;
    let mut a = [
        Arg::P(z),
        Arg::P(bufs.outputs[0]),
        u(h),
        u(w),
        u(d),
        real(s),
        Arg::L(n as u64),
    ];
    dev.run(&format!("fh_mag_{zt}"), n, &mut a)
}
