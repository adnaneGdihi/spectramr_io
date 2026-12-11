//! The body of the homomorphic bias-field stages (`transforms::device::homomorphic`): float64
//! workspaces of the whole batch, the two smoothing passes as two `hb_corr` launches.

use super::{Buffers, Dev, SizeCtx, aligned};
use crate::backend::cuda::runtime::rt::Arg;
use crate::core::error::{Error, Result};
use crate::transforms::device::{Call, Plan};

fn params(p: &Plan) -> Result<[f64; 11]> {
    p.params[..]
        .try_into()
        .map_err(|_| Error::Value("malformed homomorphic plan".into()))
}

/// `(elements, planes, f64 buffers)`.
fn counts(v: &[f64; 11]) -> (usize, usize, usize) {
    let planes = v[2] as usize;
    let n = planes * (v[3] * v[4] * v[5]) as usize;
    (n, planes, if v[0] == 0.0 { 3 } else { 6 })
}

pub(super) fn bytes(p: &Plan, _: &Call, _: &SizeCtx) -> Result<usize> {
    if p.outputs.is_empty() {
        return Ok(0);
    }
    let (n, planes, bufs) = counts(&params(p)?);
    Ok(aligned(p.tables.len()) + bufs * aligned(8 * n) + 2 * aligned(8 * planes))
}

pub(super) fn run(dev: &Dev, p: &Plan, _: &Call, bufs: &Buffers) -> Result<()> {
    if p.outputs.is_empty() {
        return Ok(());
    }
    let v = params(p)?;
    let [mode, code, _, w, h, d, k, s1, sym, extra, writes] = v;
    let (n, planes, nb) = counts(&v);
    let mut at = aligned(p.tables.len());
    let taps = dev.at(0);
    dev.l.upload(taps, &p.tables)?;
    let mut ws = Vec::new();
    for _ in 0..nb {
        ws.push(dev.at(at));
        at += aligned(8 * n);
    }
    let (peak, centre) = (dev.at(at), dev.at(at + aligned(8 * planes)));
    let f32 = Arg::U(u32::from((code as usize).is_multiple_of(2)));
    let nl = Arg::L(n as u64);
    let tag = ["f4", "f8", "c8", "c16"][code as usize];
    dev.run(
        &format!("hb_mag_{tag}"),
        n,
        &mut [Arg::P(bufs.inputs[0]), Arg::P(ws[0]), nl],
    )?;
    let smooth = |src: u64, tmp: u64, dst: u64| -> Result<()> {
        for (axis, (a, b)) in [(1u32, (src, tmp)), (2, (tmp, dst))] {
            let mut g = [
                Arg::P(a),
                Arg::P(b),
                Arg::P(taps),
                Arg::U(k as u32),
                Arg::U(s1 as u32),
                Arg::U(sym as i32 as u32),
                Arg::U(w as u32),
                Arg::U(h as u32),
                Arg::U(d as u32),
                Arg::U(axis),
                Arg::L(n as u64),
            ];
            dev.run("hb_corr", n, &mut g)?;
        }
        Ok(())
    };
    let both = writes as u32 == 3;
    let first = |i: usize| {
        if both {
            Arg::P(bufs.outputs[i])
        } else {
            Arg::P(0)
        }
    };
    let last = Arg::P(bufs.outputs[bufs.outputs.len() - 1]);
    if mode == 0.0 {
        dev.run(
            "hb_log",
            n,
            &mut [Arg::P(ws[0]), Arg::P(ws[1]), Arg::D(extra), f32, nl],
        )?;
        smooth(ws[1], ws[2], ws[0])?;
        let mut a = [Arg::P(ws[1]), Arg::P(ws[0]), first(0), last, f32, nl];
        return dev.run("hb_dec_out", n, &mut a);
    }
    let per = Arg::L((n / planes.max(1)) as u64);
    let (m, fg, num, tmp, a, dd) = (ws[0], ws[1], ws[2], ws[3], ws[4], ws[5]);
    let pb = u32::try_from(planes).map_err(|_| Error::Unsupported(format!("{planes} planes")))?;
    dev.l
        .run("hb_peak", (pb, 1), 256, &mut [Arg::P(m), Arg::P(peak), per])?;
    let mut g = [
        Arg::P(m),
        Arg::P(peak),
        Arg::P(fg),
        Arg::P(num),
        Arg::D(extra),
        f32,
        per,
        nl,
    ];
    dev.run("hb_fg", n, &mut g)?;
    smooth(num, tmp, a)?;
    smooth(fg, tmp, dd)?;
    dev.run(
        "hb_ratio",
        n,
        &mut [Arg::P(a), Arg::P(dd), Arg::P(a), f32, nl],
    )?;
    dev.l.run(
        "hb_centre",
        (pb, 1),
        256,
        &mut [Arg::P(a), Arg::P(fg), Arg::P(centre), f32, per],
    )?;
    let mut o = [
        Arg::P(bufs.inputs[0]),
        Arg::P(a),
        Arg::P(centre),
        Arg::P(fg),
        first(0),
        last,
        f32,
        per,
        nl,
    ];
    dev.run("hb_cor_out", n, &mut o)
}
