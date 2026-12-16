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

use crate::backend::cuda::runtime::common::BLOCK;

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

/// One key: `own` (self-referenced), `n` slices in blocks of `bs`, the held dtype code, and its `(c, h, w)`.
struct K {
    own: bool,
    n: usize,
    bs: usize,
    x: usize,
    c: usize,
    h: usize,
    w: usize,
}

fn keys(p: &Plan) -> Vec<K> {
    p.params[8..]
        .as_chunks::<7>()
        .0
        .iter()
        .map(|k| K {
            own: k[0] == 1.0,
            n: k[1] as usize,
            bs: k[2] as usize,
            x: k[3] as usize,
            c: k[4] as usize,
            h: k[5] as usize,
            w: k[6] as usize,
        })
        .collect()
}

fn cuts(g: &G, k: &K) -> usize {
    if g.split > 0 && !k.own { 2 } else { 1 }
}

fn sizes(p: &Plan, b: usize, ordinal: i32) -> Result<[usize; 5]> {
    let g = g(p);
    let (ts, pr) = if g.t64 {
        (16, Precision::C128)
    } else {
        (8, Precision::C64)
    };
    let (mut e, mut r, mut z, mut wk) = (b * g.s * g.c, b * 2 * g.s, 0, 0);
    for k in keys(p) {
        let dims = [k.h, k.w];
        let (a, o) = (b * k.n * k.c, b * cuts(&g, &k) * k.n);
        e = e.max(a);
        r = r.max(b * k.n);
        z = z.max(a.max(o) * k.h * k.w * ts);
        wk = wk.max(work_bytes_at(ordinal, &dims, a, pr)?);
        wk = wk.max(work_bytes_at(ordinal, &dims, o, pr)?);
    }
    Ok([
        aligned(e * 8),
        aligned(r * 4),
        aligned(z),
        aligned(z),
        aligned(wk),
    ])
}

pub(in super::super) fn bytes(p: &Plan, call: &Call, ordinal: i32) -> Result<usize> {
    Ok(sizes(p, batch(call)?, ordinal)?.iter().sum())
}

#[allow(clippy::too_many_lines)]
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
    let (f, pr, ts) = if gg.t64 {
        ("f8", Precision::C128, 16)
    } else {
        ("f4", Precision::C64, 8)
    };
    let fft =
        |src: u64, tmp: u64, planes: usize, (h, w): (usize, usize), inverse: bool| -> Result<()> {
            let hw = h * w;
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
    // Reference coils of `x` (B, n, c, hw): per item, cut and slice.
    let reference_coils = |x: u64, n: usize, c: usize, hw: usize, split: usize| -> Result<()> {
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
        let (h, w) = (gg.h, gg.w);
        let n = if gg.pe == 1.0 { w } else { h };
        let mut a = [
            Arg::P(bufs.inputs[0]),
            Arg::P(bufs.outputs[0]),
            u(b),
            u(gg.s),
            u(gg.c),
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
    let mut referenced = false;
    for (j, k) in keys(p).iter().enumerate() {
        let x = bufs.inputs[1 + j];
        let (hw, kc) = (k.h * k.w, cuts(&gg, k));
        let split = if k.own { 0 } else { gg.split };
        if k.own {
            reference_coils(x, k.n, k.c, hw, 0)?;
            referenced = false;
        } else if !referenced {
            reference_coils(bufs.inputs[0], gg.s, gg.c, gg.h * gg.w, gg.split)?;
            referenced = true;
        }
        co.l.copy(za, x, b * k.n * k.c * hw * ts)?;
        fft(za, zb, b * k.n * k.c, (k.h, k.w), true)?;
        let mut a = [
            Arg::P(za),
            Arg::P(refs),
            Arg::P(zb),
            u(b),
            u(k.n),
            u(k.c),
            u(k.bs),
            u(split),
            Arg::L(hw as u64),
        ];
        co.run(&format!("pr_combine_{f}"), b * kc * k.n * hw, BLOCK, &mut a)?;
        fft(zb, za, b * kc * k.n, (k.h, k.w), false)?;
        let x = ["f4", "f8", "h2"][k.x];
        let mut a = [
            Arg::P(zb),
            Arg::P(bufs.outputs[o + j]),
            u(b),
            u(k.n),
            u(k.bs),
            u(split),
            u(k.h),
            u(k.w),
        ];
        co.run(
            &format!("pr_emit_{f}_{x}"),
            b * kc * k.n * hw,
            BLOCK,
            &mut a,
        )?;
    }
    Ok(())
}
