//! The body of `ResolutionDegradation` (`transforms::device::resolution`): per key the complex
//! planes with `ifftshift` folded in, one batched cuFFT forward, the item's window at both ortho
//! scales, one inverse, and the way back (`fftshift` folded in, real part for a real image, a
//! pass-through item copied); with thicknesses the result goes to a scratch image and the device
//! slice-profile kernel blurs it along `D` into the output. Workspace: the tables, the planes,
//! the cuFFT work area and, with thicknesses, the scratch image (each the largest key's).

use super::sim::Sim;
use super::{Buffers, Dev, SizeCtx, aligned, u};
use crate::backend::cuda::runtime::plan::{self, Precision};
use crate::backend::cuda::runtime::rt::Arg;
use crate::core::dtype::DType;
use crate::core::error::Result;
use crate::transforms::device::{Call, Plan, image5, input};

const OP: &str = "ResolutionDegradation";

fn wide(dt: DType) -> bool {
    matches!(dt, DType::F64 | DType::C128)
}

/// `[tables, planes, work, scratch, end]` offsets and the work-area bytes.
fn regions(p: &Plan, call: &Call, ord: i32) -> Result<([usize; 5], usize)> {
    let (mut planes, mut work, mut scratch) = (0, 0, 0);
    for key in &p.reads {
        let x = input(call, key)?;
        let [b, c, h, w, d] = image5(OP, key, x)?;
        let n = b * c * h * w * d;
        let (z, prec) = if wide(x.dtype) {
            (16, Precision::C128)
        } else {
            (8, Precision::C64)
        };
        planes = planes.max(z * n);
        work = work.max(plan::work_bytes_at(ord, &[h, w], b * c * d, prec)?);
        scratch = scratch.max(n * x.dtype.size());
    }
    if p.params[2] == 0.0 {
        scratch = 0;
    }
    let t = aligned(p.tables.len());
    let z = t + aligned(planes);
    let s = z + aligned(work);
    Ok(([0, t, z, s, s + aligned(scratch)], work))
}

pub(super) fn bytes(p: &Plan, call: &Call, ctx: &SizeCtx) -> Result<usize> {
    if p.reads.is_empty() {
        return Ok(0);
    }
    Ok(regions(p, call, ctx.ordinal)?.0[4])
}

pub(super) fn run(dev: &Dev, p: &Plan, call: &Call, bufs: &Buffers) -> Result<()> {
    if p.reads.is_empty() {
        return Ok(());
    }
    let sim = Sim::new(dev.ordinal, dev.l.stream())?;
    let (r, wb) = regions(p, call, dev.ordinal)?;
    let (tab, z, work, scratch) = (dev.at(r[0]), dev.at(r[1]), dev.at(r[2]), dev.at(r[3]));
    sim.0.upload(tab, &p.tables)?;
    let (nk, kl, thick) = (
        p.params[0] as usize,
        p.params[1] as usize,
        p.params[2] != 0.0,
    );
    let b = call.items.len();
    let flags = tab + (8 * kl * b) as u64;
    for (j, key) in p.reads.iter().enumerate().take(nk) {
        let x = input(call, key)?;
        let [_, c, h, w, d] = image5(OP, key, x)?;
        let n = b * c * h * w * d;
        let win = flags + (4 * 3 * b * (1 + j)) as u64 - if thick { 0 } else { (12 * b) as u64 };
        let (sfx, cfx, prec) = match x.dtype {
            DType::F64 => ("f8", "c16", Precision::C128),
            DType::C64 => ("c8", "c8", Precision::C64),
            DType::C128 => ("c16", "c16", Precision::C128),
            _ => ("f4", "c8", Precision::C64),
        };
        let dims = [u(c), u(h), u(w), u(d)];
        let mut a = vec![Arg::P(bufs.inputs[j]), Arg::P(z)];
        a.extend(dims);
        a.push(Arg::L(n as u64));
        sim.run(&format!("rs_lift_{sfx}"), n, &mut a)?;
        let fft = |inverse| {
            plan::fftn_of(
                &sim.0,
                dev.ordinal,
                &[h, w],
                b * c * d,
                (z, z),
                (work, wb),
                (inverse, prec),
            )
        };
        fft(false)?;
        let s = 1.0 / (h * w) as f64;
        let sa = if prec == Precision::C128 {
            Arg::D(s)
        } else {
            Arg::F(s as f32)
        };
        let mut a = [
            Arg::P(z),
            Arg::P(win),
            u(h),
            u(w),
            sa,
            Arg::L((c * d) as u64),
            Arg::L(n as u64),
        ];
        sim.run(&format!("rs_mask_{cfx}"), n, &mut a)?;
        fft(true)?;
        let dst = if thick { scratch } else { bufs.outputs[j] };
        let mut a = vec![Arg::P(bufs.inputs[j]), Arg::P(z), Arg::P(dst), Arg::P(win)];
        a.extend(dims);
        a.push(Arg::L(n as u64));
        sim.run(&format!("rs_out_{sfx}"), n, &mut a)?;
        if thick {
            let kernel = if x.dtype == DType::F64 {
                "sp_corr_f8"
            } else {
                "sp_corr_f4"
            };
            let mut a = [
                Arg::P(scratch),
                Arg::P(bufs.outputs[j]),
                Arg::P(tab),
                Arg::P(flags),
                u(kl),
                u(kl / 2),
                u(d),
                Arg::L(1),
                Arg::L((n / b) as u64),
                Arg::L(n as u64),
            ];
            sim.run(kernel, n, &mut a)?;
        }
    }
    Ok(())
}
