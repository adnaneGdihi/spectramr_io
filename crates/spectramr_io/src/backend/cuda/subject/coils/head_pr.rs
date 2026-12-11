//! The body of the head's `phase_reference_rss` (`transforms::device::coil_head_pr`): the
//! reference's coil energies and reference coils, the optional support label, then per key the
//! inverse centred FFT of every coil plane, the phase-carrying RSS, the forward FFT and the
//! block-stacked emit. Workspace: energies, reference coils (reference and self-referenced keys),
//! two complex plane buffers and the cuFFT work area.

use super::super::{Buffers, Dev, aligned};
use super::{Coils, u};
use crate::backend::cuda::runtime::plan::{self, Precision, work_bytes_at};
use crate::backend::cuda::runtime::rt::Arg;
use crate::core::error::Result;
use crate::transforms::device::{Call, Plan, batch};

const BLOCK: u32 = 256;

struct G {
    t64: bool,
    c: usize,
    h: usize,
    w: usize,
    s: usize,
    split: usize,
    pe: f64,
}

fn g(p: &Plan) -> G {
    let q = |i: usize| p.params[i] as usize;
    G {
        t64: p.params[1] == 1.0,
        c: q(2),
        h: q(3),
        w: q(4),
        s: q(5),
        split: q(6),
        pe: p.params[7],
    }
}

/// Per key `(self, n, s, x64)`.
fn keys(p: &Plan) -> Vec<[f64; 4]> {
    p.params[8..]
        .chunks_exact(4)
        .map(|k| [k[0], k[1], k[2], k[3]])
        .collect()
}

fn sizes(p: &Plan, b: usize, ordinal: i32) -> Result<[usize; 5]> {
    let g = g(p);
    let (ts, pr) = if g.t64 {
        (16, Precision::C128)
    } else {
        (8, Precision::C64)
    };
    let hw = g.h * g.w;
    let cuts = if g.split > 0 { 2 } else { 1 };
    let (mut e, mut z, mut wk) = (b * g.s * g.c, 0, 0);
    for k in keys(p) {
        let n = k[1] as usize;
        e = e.max(b * n * g.c);
        let planes = (b * n * g.c).max(b * cuts * n);
        z = z.max(planes * hw * ts);
        wk = wk.max(work_bytes_at(ordinal, &[g.h, g.w], b * n * g.c, pr)?);
        wk = wk.max(work_bytes_at(ordinal, &[g.h, g.w], b * cuts * n, pr)?);
    }
    Ok([
        aligned(e * 8),
        aligned(e * 4),
        aligned(z),
        aligned(z),
        aligned(wk),
    ])
}

pub(in super::super) fn bytes(p: &Plan, call: &Call, ordinal: i32) -> Result<usize> {
    Ok(sizes(p, batch(call)?, ordinal)?.iter().sum())
}

pub(in super::super) fn run(dev: &Dev, p: &Plan, call: &Call, bufs: &Buffers) -> Result<()> {
    let co = Coils::new(dev)?;
    let b = batch(call)?;
    let gg = g(p);
    let sz = sizes(p, b, dev.ordinal)?;
    let mut at = [0u64; 5];
    let mut off = 0;
    for (i, s) in sz.iter().enumerate() {
        at[i] = dev.at(off);
        off += s;
    }
    let [energy, refs, za, zb, work] = at;
    let (f, pr) = if gg.t64 {
        ("f8", Precision::C128)
    } else {
        ("f4", Precision::C64)
    };
    let (h, w, c) = (gg.h, gg.w, gg.c);
    let hw = h * w;
    let cuts = if gg.split > 0 { 2 } else { 1 };
    let fft = |src: u64, tmp: u64, planes: usize, inverse: bool| -> Result<()> {
        let s = 1.0 / (hw as f64).sqrt();
        let s = if gg.t64 { s } else { f64::from(s as f32) };
        let m = planes * hw;
        let mut a = [
            Arg::P(src),
            Arg::P(tmp),
            Arg::L(planes as u64),
            u(h),
            u(w),
            Arg::U(0),
            Arg::D(1.0),
        ];
        co.run(&format!("hd_shift_{f}"), m, BLOCK, &mut a)?;
        plan::fftn_of(
            &co.l,
            dev.ordinal,
            &[h, w],
            planes,
            (tmp, tmp),
            (work, sz[4]),
            (inverse, pr),
        )?;
        let mut a = [
            Arg::P(tmp),
            Arg::P(src),
            Arg::L(planes as u64),
            u(h),
            u(w),
            Arg::U(1),
            Arg::D(s),
        ];
        co.run(&format!("hd_shift_{f}"), m, BLOCK, &mut a)
    };
    let reference_coils = |x: u64, n: usize, split: usize| -> Result<()> {
        let mut a = [
            Arg::P(x),
            Arg::P(energy),
            Arg::L((b * n * c) as u64),
            Arg::L(hw as u64),
        ];
        co.run(&format!("pr_energy_{f}"), b * n * c, BLOCK, &mut a)?;
        let k = if split > 0 { 2 } else { 1 };
        let mut a = [Arg::P(energy), Arg::P(refs), u(b), u(n), u(c), u(split)];
        co.run("pr_refs", b * k * n, BLOCK, &mut a)
    };
    let mut o = 0;
    if gg.pe >= 0.0 {
        let n = if gg.pe == 1.0 { w } else { h };
        let mut a = [
            Arg::P(bufs.inputs[0]),
            Arg::P(bufs.outputs[0]),
            u(b),
            u(gg.s),
            u(c),
            u(h),
            u(w),
            Arg::U(gg.pe as u32),
        ];
        co.run(&format!("pr_support_{f}"), b * gg.s * n, BLOCK, &mut a)?;
        co.run(
            "pr_eye",
            b * 16,
            BLOCK,
            &mut [Arg::P(bufs.outputs[1]), u(b)],
        )?;
        o = 2;
    }
    for (j, k) in keys(p).iter().enumerate() {
        let x = bufs.inputs[1 + j];
        let (own, n, bs) = (k[0] == 1.0, k[1] as usize, k[2] as usize);
        let split = if own { 0 } else { gg.split };
        let kc = if own { 1 } else { cuts };
        if own {
            reference_coils(x, n, 0)?;
        } else {
            reference_coils(bufs.inputs[0], gg.s, gg.split)?;
        }
        co.l.copy(za, x, b * n * c * hw * if gg.t64 { 16 } else { 8 })?;
        fft(za, zb, b * n * c, true)?;
        let mut a = [
            Arg::P(za),
            Arg::P(refs),
            Arg::P(zb),
            u(b),
            u(n),
            u(c),
            u(bs),
            u(split),
            Arg::L(hw as u64),
        ];
        co.run(&format!("pr_combine_{f}"), b * kc * n * hw, BLOCK, &mut a)?;
        fft(zb, za, b * kc * n, false)?;
        let x = if k[3] == 1.0 { "f8" } else { "f4" };
        let mut a = [
            Arg::P(zb),
            Arg::P(bufs.outputs[o + j]),
            u(b),
            u(n),
            u(bs),
            u(split),
            u(h),
            u(w),
        ];
        co.run(&format!("pr_emit_{f}_{x}"), b * kc * n * hw, BLOCK, &mut a)?;
    }
    Ok(())
}
