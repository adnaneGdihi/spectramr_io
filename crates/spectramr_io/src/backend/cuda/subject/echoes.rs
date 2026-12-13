//! The body of `BundleMultiEcho` (`transforms::device::echoes`): the count-only mode is a plain
//! upload (`copy`); the echo mode uploads the read bytes once and casts each echo into place.

use super::{Buffers, Dev, SizeCtx, aligned, copy};
use crate::backend::cuda::runtime::rt::Arg;
use crate::core::error::{Error, Result};
use crate::transforms::device::{Call, Plan};

const BLOCK: u32 = 256;
const SIZES: [u32; 11] = [1, 1, 2, 2, 4, 4, 8, 8, 2, 4, 8];

fn echo_mode(p: &Plan) -> bool {
    p.params.first() == Some(&-1.0)
}

pub(super) fn bytes(p: &Plan, call: &Call, ctx: &SizeCtx) -> Result<usize> {
    if !echo_mode(p) {
        return copy::bytes(p, call, ctx);
    }
    let v = &p.params;
    Ok(aligned(v[v.len() - 3] as usize))
}

pub(super) fn run(dev: &Dev, p: &Plan, call: &Call, bufs: &Buffers) -> Result<()> {
    if !echo_mode(p) {
        return copy::run(dev, p, call, bufs);
    }
    let bad = || Error::Value("malformed BundleMultiEcho plan".into());
    let v: Vec<usize> = p.params.iter().skip(1).map(|&x| x as usize).collect();
    let [f64_, echoes] = [v[0], v[1]];
    let tail = v.get(v.len() - 3..).ok_or_else(bad)?;
    let (eb, n_at, a_at) = (tail[0], tail[1], tail[2]);
    if eb > 0 {
        dev.l
            .upload(dev.at(0), p.tables.get(..eb).ok_or_else(bad)?)?;
    }
    dev.l
        .upload(bufs.outputs[1], p.tables.get(n_at..a_at).ok_or_else(bad)?)?;
    dev.l
        .upload(bufs.outputs[2], p.tables.get(a_at..).ok_or_else(bad)?)?;
    let (tag, size) = if f64_ == 1 {
        ("me_echo_d", 8)
    } else {
        ("me_echo_f", 4)
    };
    for k in 0..echoes {
        let e = v.get(2 + 11 * k..13 + 11 * k).ok_or_else(bad)?;
        let (at, code, out) = (e[0], e[1], e[2]);
        let (o, s) = (&e[3..7], &e[7..11]);
        let n: usize = o.iter().product();
        if n == 0 {
            continue;
        }
        let mut a = [
            Arg::P(dev.at(at)),
            Arg::P(bufs.outputs[0] + (size * out) as u64),
            Arg::U(code as u32),
            Arg::U(*SIZES.get(code).ok_or_else(bad)?),
            Arg::U(o[1] as u32),
            Arg::U(o[2] as u32),
            Arg::U(o[3] as u32),
            Arg::L(s[0] as u64),
            Arg::L(s[1] as u64),
            Arg::L(s[2] as u64),
            Arg::L(s[3] as u64),
            Arg::L(n as u64),
        ];
        let bx = u32::try_from(n.div_ceil(BLOCK as usize))
            .map_err(|_| Error::Unsupported(format!("an echo of {n} values")))?;
        dev.l.run(tag, (bx, 1), BLOCK, &mut a)?;
    }
    Ok(())
}
