//! `Blur` (`RandomBlur` with its record) on the device: each item's sigmas are its `std` over the
//! image spacing (the item's `spacing` option, 1 mm when absent), the taps are the host's
//! `gaussian_weights_scipy(sigma, 4)`, and `gs_pass_reflect` runs NI_Correlate1D's symmetric loop in float64 with
//! the reflect extension, rounding to float32 after each axis: bitwise the host's three passes.
//! A sigma the host skips (<= 1e-15) runs as the one-tap identity, which is exact.

use super::common::{Opts, aligned, build_opts, u};
use super::{Call, Dev};
use crate::backend::cuda::runtime::rt::Arg;
use crate::core::error::{Error, Result};
use crate::core::meta::Meta;
use crate::kernels::conv::gaussian_weights_scipy;
use crate::transforms::stage::filters::Blur;

/// An item's `key` option (three positive numbers), removed from the stage options.
pub(super) fn split_triple(opts: &[(String, Meta)], key: &str) -> Result<(Opts, Option<[f64; 3]>)> {
    let (s, rest): (Vec<_>, Vec<_>) = opts.iter().cloned().partition(|(n, _)| n == key);
    let Some((_, m)) = s.into_iter().next() else {
        return Ok((rest, None));
    };
    let v: Vec<f64> = match m {
        Meta::Floats { values, .. } => values,
        Meta::Tuple(v) | Meta::List(v) => v
            .into_iter()
            .map(|e| match e {
                Meta::Float(f) => Ok(f),
                Meta::Int(i) => Ok(i as f64),
                _ => Err(Error::Value(format!("{key} entries must be numbers"))),
            })
            .collect::<Result<_>>()?,
        _ => return Err(Error::Value(format!("{key} must be three numbers"))),
    };
    match v.as_slice() {
        &[a, b, c] if v.iter().all(|s| s.is_finite() && *s > 0.0) => Ok((rest, Some([a, b, c]))),
        _ => Err(Error::Value(format!(
            "{key} {v:?} must be three positive numbers"
        ))),
    }
}

fn split_spacing(opts: &[(String, Meta)]) -> Result<(Opts, [f64; 3])> {
    let (rest, v) = split_triple(opts, "spacing")?;
    Ok((rest, v.unwrap_or([1.0; 3])))
}

/// Per axis: the taps of every item, back to back, and each item's offset and radius.
type Plan = [(Vec<f64>, Vec<u32>, Vec<u32>); 3];

fn plan(call: &Call) -> Result<Plan> {
    let mut p: Plan = Default::default();
    for k in 0..call.shape[0] {
        let (opts, sp) = split_spacing(&call.items[k])?;
        let std = build_opts::<Blur>(opts)?.std.get(call.image)?;
        if std.len() != 1 && std.len() != 3 {
            return Err(Error::Value(format!("Blur std of {} values", std.len())));
        }
        for (a, (w, off, r)) in p.iter_mut().enumerate() {
            let s = if std.len() == 1 { std[0] } else { std[a] } / sp[a];
            let taps = if s <= 1e-15 {
                vec![1.0]
            } else {
                gaussian_weights_scipy(s, 4.0)?
            };
            off.push(u32::try_from(w.len()).map_err(|_| Error::Value("too many taps".into()))?);
            r.push((taps.len() / 2) as u32);
            w.extend(taps);
        }
    }
    Ok(p)
}

/// Table and scratch bytes: the taps, offsets and radii of three axes, and one batch-sized
/// float32 intermediate.
pub(super) fn table_bytes(call: &Call) -> Result<usize> {
    let b = call.shape[0];
    let n: usize = call.shape.iter().product();
    let taps: usize = plan(call)?.iter().map(|(w, ..)| aligned(8 * w.len())).sum();
    Ok(taps + 6 * aligned(4 * b) + aligned(4 * n))
}

pub(super) fn blur(dev: &Dev, call: &Call, (x, out): (u64, u64)) -> Result<()> {
    let p = plan(call)?;
    let mut sc = super::intensity::scratch(dev);
    let n = dev.elems();
    let tmp = sc.take(4 * n)?;
    let [_, c, nx, ny, nz] = call.shape;
    // x -> out (X), out -> tmp (Y), tmp -> out (Z).
    let route = [(x, out), (out, tmp), (tmp, out)];
    for (axis, ((w, off, r), (src, dst))) in p.iter().zip(route).enumerate() {
        let tw = super::intensity::up(dev, &mut sc, w)?;
        let to = super::intensity::up(dev, &mut sc, off)?;
        let tr = super::intensity::up(dev, &mut sc, r)?;
        let mut a = [
            Arg::P(src),
            Arg::P(dst),
            Arg::P(tw),
            Arg::P(to),
            Arg::P(tr),
            u(axis),
            u(c),
            u(nx),
            u(ny),
            u(nz),
            Arg::L(n as u64),
        ];
        dev.runc("gs_pass_reflect", n, &mut a)?;
    }
    Ok(())
}
