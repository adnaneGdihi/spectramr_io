//! The body of `CoilCombineTransform` at the head mount (`transforms::device::coil_head`): each
//! key's step program over `(B, C, D, H, W)` planes in its compute precision. Workspace: two
//! complex and two real plane buffers sized for the largest key, the divisor table and the cuFFT
//! work area.

use super::super::{Buffers, Dev, aligned};
use super::{Coils, u};
use crate::backend::cuda::runtime::plan::{self, Precision, work_bytes_at};
use crate::backend::cuda::runtime::rt::Arg;
use crate::core::error::Result;
use crate::transforms::device::{Call, Plan, batch, image5, input};

use crate::backend::cuda::runtime::common::BLOCK;

struct Key {
    p: [f64; 12],
    hw: (usize, usize),
    d: usize,
    d_out: usize,
}

fn keys(p: &Plan, call: &Call) -> Result<Vec<Key>> {
    (0..p.reads.len())
        .map(|j| {
            let [_, _, h, w, d] = image5(call.name, &p.reads[j], input(call, &p.reads[j])?)?;
            let mut q = [0.0; 12];
            q.copy_from_slice(&p.params[1 + 12 * j..13 + 12 * j]);
            let d_out = if q[7] == 2.0 { d / 2 } else { d };
            Ok(Key {
                p: q,
                hw: (h, w),
                d,
                d_out,
            })
        })
        .collect()
}

fn precision(k: &Key) -> (usize, Precision, &'static str) {
    if k.p[1] == 1.0 {
        (8, Precision::C128, "f8")
    } else {
        (4, Precision::C64, "f4")
    }
}

/// `[complex a, complex b, real a, real b, table, fft work]`.
fn sizes(ks: &[Key], b: usize, ordinal: i32, table: usize) -> Result<[usize; 6]> {
    let (mut z, mut r, mut w) = (0, 0, 0);
    for k in ks {
        let (ts, pr, _) = precision(k);
        let n = b * k.p[2] as usize * k.d * k.hw.0 * k.hw.1;
        z = z.max(2 * n * ts);
        r = r.max(n * ts);
        let dims = [k.hw.0, k.hw.1];
        if k.p[3] == 1.0 {
            w = w.max(work_bytes_at(
                ordinal,
                &dims,
                b * k.p[2] as usize * k.d,
                pr,
            )?);
        }
        if k.p[7] != 0.0 {
            w = w.max(work_bytes_at(ordinal, &dims, b * k.d_out, pr)?);
        }
    }
    Ok([
        aligned(z),
        aligned(z),
        aligned(r),
        aligned(r),
        aligned(table),
        aligned(w),
    ])
}

pub(in super::super) fn bytes(p: &Plan, call: &Call, ordinal: i32) -> Result<usize> {
    Ok(
        sizes(&keys(p, call)?, batch(call)?, ordinal, p.tables.len())?
            .iter()
            .sum(),
    )
}

#[allow(clippy::too_many_lines)]
pub(in super::super) fn run(dev: &Dev, p: &Plan, call: &Call, bufs: &Buffers) -> Result<()> {
    let co = Coils::new(dev)?;
    let b = batch(call)?;
    let ks = keys(p, call)?;
    let sz = sizes(&ks, b, dev.ordinal, p.tables.len())?;
    let mut at = [0u64; 6];
    let mut off = 0;
    for (i, s) in sz.iter().enumerate() {
        at[i] = dev.at(off);
        off += s;
    }
    let [za, zb, ra, rb, table, work] = at;
    if !p.tables.is_empty() {
        co.l.upload(table, &p.tables)?;
    }
    let mut tab = table;
    for (j, k) in ks.iter().enumerate() {
        let q = &k.p;
        let (ts, pr, f) = precision(k);
        let (h, w) = k.hw;
        let hw = h * w;
        let (c, d) = (q[2] as usize, k.d);
        let n = b * c * d * hw;
        let fft = |src: u64, planes: usize, inverse: bool| -> Result<()> {
            let s = 1.0 / (hw as f64).sqrt();
            let s = if ts == 4 { f64::from(s as f32) } else { s };
            let m = planes * hw;
            co.run(
                &format!("hd_shift_{f}"),
                m,
                BLOCK,
                &mut [
                    Arg::P(src),
                    Arg::P(zb),
                    Arg::L(planes as u64),
                    u(h),
                    u(w),
                    Arg::U(0),
                    Arg::D(1.0),
                ],
            )?;
            plan::fftn_of(
                &co.l,
                dev.ordinal,
                &[h, w],
                planes,
                (zb, zb),
                (work, sz[5]),
                (inverse, pr),
            )?;
            co.run(
                &format!("hd_shift_{f}"),
                m,
                BLOCK,
                &mut [
                    Arg::P(zb),
                    Arg::P(src),
                    Arg::L(planes as u64),
                    u(h),
                    u(w),
                    Arg::U(1),
                    Arg::D(s),
                ],
            )
        };
        let real_in = q[0] >= 4.0;
        let first = if real_in { ra } else { za };
        co.run(
            &format!("hd_load_{f}"),
            n,
            BLOCK,
            &mut [
                Arg::P(bufs.inputs[j]),
                Arg::U(q[0] as u32),
                Arg::P(first),
                u(b),
                u(c),
                u(h),
                u(w),
                u(d),
            ],
        )?;
        let (mut cur, mut cplx, mut ch, mut dd) = (first, !real_in, c, d);
        if q[3] == 1.0 {
            fft(za, b * c * d, true)?;
        }
        match q[4] as u32 {
            1 => {
                let g = q[5] as usize;
                co.run(
                    &format!("hd_rss_{f}"),
                    b * g * d * hw,
                    BLOCK,
                    &mut [
                        Arg::P(cur),
                        Arg::U(u32::from(cplx)),
                        Arg::P(rb),
                        u(b),
                        u(c),
                        u(g),
                        Arg::U(q[6] as u32),
                        Arg::L((d * hw) as u64),
                    ],
                )?;
                (cur, cplx, ch) = (rb, false, g);
            }
            2 => {
                co.run(
                    &format!("hd_mag_{f}"),
                    n,
                    BLOCK,
                    &mut [Arg::P(cur), Arg::P(ra), Arg::L(n as u64)],
                )?;
                (cur, cplx) = (ra, false);
            }
            _ => {}
        }
        if q[7] != 0.0 {
            dd = k.d_out;
            co.run(
                &format!("hd_join_{f}"),
                b * dd * hw,
                BLOCK,
                &mut [
                    Arg::P(cur),
                    Arg::P(za),
                    u(b),
                    u(d),
                    u(dd),
                    Arg::L(hw as u64),
                ],
            )?;
            fft(za, b * dd, false)?;
            (cur, cplx) = (za, true);
            if q[8] == 1.0 {
                let m = b * dd * hw;
                co.run(
                    &format!("hd_mag_{f}"),
                    m,
                    BLOCK,
                    &mut [Arg::P(za), Arg::P(ra), Arg::L(m as u64)],
                )?;
                (cur, cplx) = (ra, false);
            }
        }
        let nd = q[11] as usize;
        if nd > 0 {
            let per = ch * dd * hw;
            co.run(
                &format!("hd_div_{f}"),
                b * per,
                BLOCK,
                &mut [
                    Arg::P(cur),
                    Arg::P(tab),
                    u(nd),
                    Arg::L(per as u64),
                    Arg::L((b * per) as u64),
                ],
            )?;
            tab += (b * nd * 8) as u64;
        }
        let _ = cplx;
        let x = ["f4", "f8", "h2"][q[10] as usize];
        let x = if q[9] == 0.0 { f } else { x };
        co.run(
            &format!("hd_emit_{f}_{x}"),
            b * ch * dd * hw,
            BLOCK,
            &mut [
                Arg::P(cur),
                Arg::P(bufs.outputs[j]),
                Arg::U(q[9] as u32),
                u(b),
                u(ch),
                u(h),
                u(w),
                u(dd),
            ],
        )?;
    }
    Ok(())
}
