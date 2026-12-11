//! The body of `KSpaceTruncation` (`transforms::device::truncation`). Images run one after the
//! other through one workspace: the lifted planes, their window, and the cuFFT work area.

use super::{Buffers, Dev, MODULE, SizeCtx, aligned};
use crate::backend::cuda::runtime::plan;
use crate::backend::cuda::runtime::rt::{Arg, Launch};
use crate::core::dtype::DType;
use crate::core::error::Result;
use crate::transforms::device::{Call, Plan, input};

/// `(planes * D, h, w, kh, kw, D, complex128)` of each resampled image.
fn grids(p: &Plan, call: &Call) -> Result<Vec<(usize, [usize; 5], bool)>> {
    let (kh, kw) = (p.params[0] as usize, p.params[1] as usize);
    let mut out = Vec::new();
    for (j, key) in p.reads.iter().enumerate() {
        let Some(&mode) = p.params.get(4 + j) else {
            break;
        };
        if mode == 0.0 {
            continue;
        }
        let s = &input(call, key)?.shape;
        out.push((s[0] * s[1] * s[4], [s[2], s[3], kh, kw, s[4]], mode == 2.0));
    }
    Ok(out)
}

/// `(spectrum, window, fft work)` byte offsets and the total, on `ordinal`.
fn layout(p: &Plan, call: &Call, ordinal: i32) -> Result<([usize; 3], usize, usize)> {
    let l = Launch::new(&MODULE, ordinal, 0)?;
    let (mut spec, mut win, mut work) = (0, 0, 0);
    for (planes, [h, w, kh, kw, _], double) in grids(p, call)? {
        let z = if double { 16 } else { 8 };
        spec = spec.max(aligned(planes * h * w * z));
        win = win.max(aligned(planes * kh * kw * z));
        work = work.max(plan::work_bytes_of(&l, ordinal, &[h, w], planes, double)?);
        work = work.max(plan::work_bytes_of(&l, ordinal, &[kh, kw], planes, double)?);
    }
    Ok(([0, spec, spec + win], spec + win + aligned(work), work))
}

pub(super) fn bytes(p: &Plan, call: &Call, ctx: &SizeCtx) -> Result<usize> {
    Ok(layout(p, call, ctx.ordinal)?.1)
}

pub(super) fn run(dev: &Dev, p: &Plan, call: &Call, bufs: &Buffers) -> Result<()> {
    let (kh, kw, h0, w0) = (p.params[0], p.params[1], p.params[2], p.params[3]);
    let ([spec, win, fft], _, work) = layout(p, call, dev.ordinal)?;
    let (z, u, work) = (dev.at(spec), dev.at(win), (dev.at(fft), work));
    let (kh, kw) = (kh as usize, kw as usize);
    let mut images = 0;
    for (j, key) in p.reads.iter().enumerate() {
        let Some(&mode) = p.params.get(4 + j) else {
            break;
        };
        images += 1;
        let t = input(call, key)?;
        let [_, _, h, w, d] = [t.shape[0], t.shape[1], t.shape[2], t.shape[3], t.shape[4]];
        let planes = t.shape[0] * t.shape[1];
        let (x, out) = (bufs.inputs[j], bufs.outputs[j]);
        let sz = |n: usize| Arg::U(n as u32);
        if mode == 0.0 {
            let mut a = [
                Arg::P(x),
                Arg::P(out),
                Arg::L(planes as u64),
                sz(h),
                sz(w),
                sz(d),
                sz(kh),
                sz(kw),
            ];
            dev.run(
                &format!("tr_cut{}", t.dtype.size()),
                planes * kh * kw * d,
                &mut a,
            )?;
            continue;
        }
        let double = mode == 2.0;
        let tag = match t.dtype {
            DType::F32 => "f4",
            DType::C64 => "c8",
            DType::F64 => "f8",
            _ => "c16",
        };
        let (zt, n) = (if double { "c16" } else { "c8" }, planes * d);
        let mut a = [Arg::P(x), Arg::P(z), Arg::L(n as u64), sz(h), sz(w), sz(d)];
        dev.run(&format!("tr_pack_{tag}"), n * h * w, &mut a)?;
        plan::fftn_of(
            &dev.l,
            dev.ordinal,
            &[h, w],
            n,
            (z, z),
            work,
            (false, double),
        )?;
        let fs = 1.0 / ((h * w) as f64).sqrt();
        let real = |v: f64| if double { Arg::D(v) } else { Arg::F(v as f32) };
        let mut a = [
            Arg::P(z),
            Arg::P(u),
            Arg::L(n as u64),
            sz(h),
            sz(w),
            sz(kh),
            sz(kw),
            real(fs),
        ];
        dev.run(&format!("tr_window_{zt}"), n * kh * kw, &mut a)?;
        plan::fftn_of(
            &dev.l,
            dev.ordinal,
            &[kh, kw],
            n,
            (u, u),
            work,
            (true, double),
        )?;
        let inv = 1.0 / ((kh * kw) as f64).sqrt();
        let s = ((kh * kw) as f64 / (h * w) as f64).sqrt();
        let mut a = [
            Arg::P(u),
            Arg::P(out),
            Arg::L(planes as u64),
            sz(kh),
            sz(kw),
            sz(d),
            real(inv),
            real(s),
        ];
        dev.run(&format!("tr_unpack_{tag}"), planes * kh * kw * d, &mut a)?;
    }
    let b = input(call, &p.reads[0])?.shape[0];
    let mut a = [
        Arg::P(bufs.outputs[images]),
        Arg::U(b as u32),
        Arg::L(h0 as u64),
        Arg::L(w0 as u64),
    ];
    dev.run("tr_matrix", b, &mut a)?;
    if let Some(key) = p.reads.get(images) {
        let s = input(call, key)?;
        let tag = match s.dtype {
            DType::F32 => "f4",
            DType::F64 => "f8",
            DType::I32 => "i4",
            _ => "i8",
        };
        let n = s.shape.get(1).copied().unwrap_or(1);
        let (sh, sw) = ((h0 / kh as f64) as f32, (w0 / kw as f64) as f32);
        let mut a = [
            Arg::P(bufs.inputs[images]),
            Arg::U(n as u32),
            Arg::P(bufs.outputs[images + 1]),
            Arg::U(b as u32),
            Arg::F(sh),
            Arg::F(sw),
        ];
        dev.run(&format!("tr_spacing_{tag}"), b, &mut a)?;
    }
    Ok(())
}
