//! The body of `SimulateULFFromQMaps` (`transforms::device::qmap_ulf`): the T1 median check
//! (radix selection of each item's positive T1, then a status), then per render the Ernst planes,
//! one batched cuFFT forward, the scale with the items' normals (device draws at the host's
//! counters) and tones, one inverse, and the magnitude; the identity affine of each new image.
//! Workspace: the tables, the planes, the cuFFT work area, the normals (`8 B n`), the selection
//! keys (`4 B n`), state, histograms and counts.

use super::sim::Sim;
use super::{Buffers, Dev, SizeCtx, aligned, u};
use crate::backend::cuda::degrade as deg;
use crate::backend::cuda::runtime::plan::{self, Precision};
use crate::backend::cuda::runtime::rt::Arg;
use crate::core::dtype::DType;
use crate::core::error::Result;
use crate::transforms::device::{Call, Plan, image5, input};
use crate::transforms::project::qmap_ulf::{CLASS, T1_MS};

/// `[tables, planes, work, normals, keys, state, hist, count, weight, end]` and the work bytes.
fn regions(p: &Plan, call: &Call, ord: i32) -> Result<([usize; 10], usize, [usize; 5])> {
    let d = image5(CLASS, &p.reads[1], input(call, &p.reads[1])?)?;
    let [b, c, h, w, z] = d;
    let n = b * c * h * w * z;
    let wb = plan::work_bytes_at(ord, &[h, w], b * z * c, Precision::C64)?;
    let sizes = [
        p.tables.len(),
        8 * n,
        wb,
        8 * n,
        4 * n,
        20 * b,
        2048 * b,
        4 * b,
        4 * b,
    ];
    let mut r = [0; 10];
    for i in 0..9 {
        r[i + 1] = r[i] + aligned(sizes[i]);
    }
    Ok((r, wb, d))
}

pub(super) fn bytes(p: &Plan, call: &Call, ctx: &SizeCtx) -> Result<usize> {
    Ok(regions(p, call, ctx.ordinal)?.0[9])
}

pub(super) fn run(dev: &Dev, p: &Plan, call: &Call, bufs: &Buffers) -> Result<()> {
    let (r, wb, [b, c, h, w, z]) = regions(p, call, dev.ordinal)?;
    let stream = dev.l.stream();
    let sim = Sim::new(dev.ordinal, stream)?;
    let at = |i: usize| dev.at(r[i]);
    let (tab, zb, work, nzs, keys, state, hist, count, weight) = (
        at(0),
        at(1),
        at(2),
        at(3),
        at(4),
        at(5),
        at(6),
        at(7),
        at(8),
    );
    sim.0.upload(tab, &p.tables)?;
    let (n, per) = (b * c * h * w * z, c * h * w * z);
    let wide = input(call, &p.reads[1])?.dtype == DType::F64;
    let sfx = if wide { "f8" } else { "f4" };
    // The T1 median check.
    sim.0.zero(count, 4 * b)?;
    let mut a = [
        Arg::P(bufs.inputs[1]),
        Arg::P(keys),
        Arg::P(count),
        Arg::L(per as u64),
        Arg::L(n as u64),
    ];
    sim.run(&format!("ulf_keys_{sfx}"), n, &mut a)?;
    let mut a = [
        Arg::P(state),
        Arg::P(hist),
        Arg::P(weight),
        Arg::P(count),
        u(b),
        Arg::F(0.5),
        u(1),
    ];
    sim.run("q_init_count", 512 * b, &mut a)?;
    let blocks = per.div_ceil(256 * 8).clamp(1, 120) as u32;
    for shift in [24u32, 16, 8, 0] {
        let mut a = [
            Arg::P(keys),
            u(per),
            Arg::U(shift),
            Arg::P(state),
            Arg::P(hist),
        ];
        sim.0.run("q_hist", (blocks, b as u32), 256, &mut a)?;
        let mut a = [Arg::P(hist), Arg::P(state), u(b), Arg::U(shift)];
        sim.run("q_pick", 2 * b, &mut a)?;
    }
    sim.0.zero(bufs.status, 4 * b)?;
    let mut a = [
        Arg::P(state),
        Arg::P(count),
        Arg::P(bufs.status),
        Arg::P(bufs.aux(b)),
        Arg::D(T1_MS.0),
        Arg::D(T1_MS.1),
        u(b),
    ];
    sim.run("ulf_units", b, &mut a)?;
    // The renders.
    let (renders, nj, floats) = (
        p.params[0] as usize,
        p.params[1] as usize,
        p.params[2 + 2 * p.params[0] as usize] as usize,
    );
    let tone = tab + (4 * 6 * renders) as u64;
    let wts0 = tone + (8 * nj * w) as u64;
    let after = (4 * floats).div_ceil(8) * 8;
    let eye = tab + after as u64;
    let seeds: Vec<u64> = p.tables[after + 128..]
        .as_chunks::<8>()
        .0
        .iter()
        .map(|v| u64::from_ne_bytes(*v))
        .collect();
    let s = 1.0 / ((h * w) as f32).sqrt();
    let dims = [u(c), u(h), u(w), u(z)];
    for rr in 0..renders {
        let mut a = vec![
            Arg::P(bufs.inputs[0]),
            Arg::P(bufs.inputs[1]),
            Arg::P(bufs.inputs[2]),
            Arg::P(zb),
            Arg::P(tab + (24 * rr) as u64),
        ];
        a.extend(dims);
        a.push(Arg::L(n as u64));
        sim.run(&format!("ulf_mxy_{sfx}"), n, &mut a)?;
        let fft = |inv| {
            plan::fftn_of(
                &sim.0,
                dev.ordinal,
                &[h, w],
                b * z * c,
                (zb, zb),
                (work, wb),
                (inv, Precision::C64),
            )
        };
        fft(false)?;
        let (sigma, noise) = (p.params[2 + 2 * rr] as f32, p.params[3 + 2 * rr] != 0.0);
        if noise {
            for (k, &seed) in seeds.iter().enumerate().take(b) {
                let out = nzs + (8 * k * per) as u64;
                deg::draws(
                    dev.ordinal,
                    stream,
                    seed,
                    (2 * rr * per) as u64,
                    2 * per,
                    true,
                    out,
                )?;
            }
        }
        let wts = wts0 + (8 * rr * b * z * c * h * nj) as u64;
        let mut a = vec![
            Arg::P(zb),
            Arg::P(nzs),
            Arg::P(wts),
            Arg::P(tone),
            Arg::F(s),
            Arg::F(sigma),
            u(usize::from(noise)),
            u(nj),
        ];
        a.extend(dims);
        a.push(Arg::L(n as u64));
        sim.run("ulf_add", n, &mut a)?;
        fft(true)?;
        let mut a = vec![Arg::P(zb), Arg::P(bufs.outputs[rr]), Arg::F(s)];
        a.extend(dims);
        a.push(Arg::L(n as u64));
        sim.run("ulf_out", n, &mut a)?;
        let mut a = [Arg::P(eye), Arg::P(bufs.outputs[renders + rr]), u(b)];
        sim.run("ulf_eye", 16 * b, &mut a)?;
    }
    Ok(())
}
