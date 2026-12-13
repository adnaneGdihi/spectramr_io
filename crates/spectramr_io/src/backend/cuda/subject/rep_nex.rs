//! The body of `RepetitionAverage` / `RepetitionTarget` (`transforms::device::rep_nex`): the plan's
//! tables uploaded once, then per group one rotation launch (when a term is aligned) and one
//! ordered-combination launch per output slab.

use super::{Buffers, Dev, SizeCtx, aligned};
use crate::backend::cuda::runtime::rt::Arg;
use crate::core::error::{Error, Result};
use crate::transforms::device::{Call, Plan, batch};

const BLOCK: u32 = 256;

struct Group {
    read: usize,
    n: usize,
    dims: [usize; 3],
    voff_at: usize,
    combos: Vec<[usize; 6]>,
}

fn groups(p: &Plan) -> Result<(bool, Vec<Group>)> {
    let bad = || Error::Value("malformed repetition plan".into());
    let v: Vec<usize> = p.params.iter().map(|&x| x as usize).collect();
    let (f64_, count) = (*v.first().ok_or_else(bad)? == 1, *v.get(1).ok_or_else(bad)?);
    let mut at = 2;
    let mut out = Vec::new();
    for _ in 0..count {
        let g = v.get(at..at + 7).ok_or_else(bad)?;
        let mut combos = Vec::new();
        at += 7;
        for _ in 0..g[6] {
            let c = v.get(at..at + 6).ok_or_else(bad)?;
            combos.push([c[0], c[1], c[2], c[3], c[4], c[5]]);
            at += 6;
        }
        out.push(Group {
            read: g[0],
            n: g[1],
            dims: [g[2], g[3], g[4]],
            voff_at: g[5],
            combos,
        });
    }
    Ok((f64_, out))
}

/// `(voff, terms, scale)` byte offsets in the tables and the tables' length.
fn layout(t: &[u8]) -> Result<([usize; 3], usize)> {
    let word = |i: usize| -> Result<usize> {
        let b: [u8; 8] = t
            .get(8 * i..8 * i + 8)
            .and_then(|s| s.try_into().ok())
            .ok_or_else(|| Error::Value("malformed repetition tables".into()))?;
        Ok(u64::from_ne_bytes(b) as usize)
    };
    let (nv, nt, ns) = (word(0)?, word(1)?, word(2)?);
    let v = 24;
    let tt = v + 8 * nv;
    let s = (tt + 4 * nt).div_ceil(8) * 8;
    Ok(([v, tt, s], s + 8 * ns))
}

/// The rotation tables of every group, after the uploaded tables.
fn rot_bytes(p: &Plan, b: usize) -> Result<usize> {
    let (f64_, gs) = groups(p)?;
    let sz = if f64_ { 16 } else { 8 };
    Ok(gs
        .iter()
        .map(|g| aligned(b * g.n * g.dims[0] * g.dims[1] * sz))
        .sum())
}

pub(super) fn bytes(p: &Plan, call: &Call, _: &SizeCtx) -> Result<usize> {
    Ok(aligned(layout(&p.tables)?.1) + rot_bytes(p, batch(call)?)?)
}

pub(super) fn run(dev: &Dev, p: &Plan, call: &Call, bufs: &Buffers) -> Result<()> {
    let b = batch(call)?;
    let (f64_, gs) = groups(p)?;
    let ([v, t, s], len) = layout(&p.tables)?;
    dev.l.upload(dev.at(0), &p.tables)?;
    let (tag, sz) = if f64_ { ("d", 16) } else { ("f", 8) };
    // Rotations are computed only when some term is aligned (an odd term code).
    let rotate = p.tables[t..s]
        .as_chunks::<4>()
        .0
        .iter()
        .map(|w| i32::from_ne_bytes(*w))
        .any(|v| v >= 0 && v & 1 == 1);
    let mut rot = dev.at(aligned(len));
    for g in &gs {
        let [sl, c, l] = g.dims;
        let planes = sl * c;
        let voff = dev.at(v + 8 * g.voff_at);
        let x = bufs.inputs[g.read];
        if rotate {
            let ny = u32::try_from(b * g.n)
                .ok()
                .filter(|&y| y < 65536)
                .ok_or_else(|| Error::Unsupported(format!("{b} items x {} repetitions", g.n)))?;
            let mut a = [
                Arg::P(x),
                Arg::P(voff),
                Arg::P(rot),
                Arg::U(g.n as u32),
                Arg::U(planes as u32),
                Arg::L(l as u64),
            ];
            dev.l
                .run(&format!("rn_rot_{tag}"), (planes as u32, ny), BLOCK, &mut a)?;
        }
        let per = planes * l;
        for &[out, item, slice, part, ta, sa] in &g.combos {
            let mut a = [
                Arg::P(x),
                Arg::P(voff),
                Arg::P(rot),
                Arg::P(bufs.outputs[out]),
                Arg::P(dev.at(t + 4 * ta)),
                Arg::P(dev.at(s + 8 * sa)),
                Arg::U(g.n as u32),
                Arg::U(c as u32),
                Arg::L(l as u64),
                Arg::L(per as u64),
                Arg::L(item as u64),
                Arg::L(slice as u64),
                Arg::L(part as u64),
            ];
            let bx = u32::try_from(per.div_ceil(BLOCK as usize))
                .map_err(|_| Error::Unsupported(format!("{per} values per item")))?;
            dev.l
                .run(&format!("rn_comb_{tag}"), (bx, b as u32), BLOCK, &mut a)?;
        }
        rot += aligned(b * g.n * planes * sz) as u64;
    }
    Ok(())
}
