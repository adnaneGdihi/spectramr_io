//! The body of `SfcConformalFmriKeys` (`transforms::device::sfc_keys`): the Jacobian, the grid and
//! the regressor by one launch each, the label ids and field strength uploaded into their outputs
//! through pinned staging, an override tensor copied device to device, then the Jacobian's status.

use super::{Buffers, Dev, SizeCtx, u};
use crate::backend::cuda::runtime::rt::Arg;
use crate::core::error::{Error, Result};
use crate::transforms::device::sfc_keys::{DESIGN, GRID_KIND, HEAD, JACOBIAN, PASS, REC, UPLOAD};
use crate::transforms::device::{Call, Plan};

pub(super) fn bytes(_: &Plan, _: &Call, _: &SizeCtx) -> Result<usize> {
    Ok(0)
}

fn tag(rec: &[f64]) -> (&'static str, u32) {
    let t = rec[1] as u32;
    (if t % 2 == 1 { "f8" } else { "f4" }, t / 2)
}

pub(super) fn run(dev: &Dev, p: &Plan, call: &Call, bufs: &Buffers) -> Result<()> {
    let [map, p0, p1, bound] = <[f64; HEAD]>::try_from(&p.params[..HEAD])
        .map_err(|_| Error::Value("malformed SfcConformalFmriKeys plan".into()))?;
    let mut table = 0;
    let mut plane = None;
    let outs = p.outputs.iter().zip(p.params[HEAD..].chunks(REC));
    for ((o, rec), &out) in outs.zip(bufs.outputs) {
        let n: usize = o.shape.iter().product();
        let kind = rec[0];
        if kind == UPLOAD {
            let end = table + n * o.dtype.size();
            let bytes = p
                .tables
                .get(table..end)
                .ok_or_else(|| Error::Value("malformed SfcConformalFmriKeys table".into()))?;
            dev.l.upload(out, bytes)?;
            table = end;
        } else if kind == PASS {
            let src = *bufs
                .inputs
                .get(rec[1] as usize)
                .ok_or_else(|| Error::Value("malformed SfcConformalFmriKeys read".into()))?;
            dev.l.copy(out, src, n * o.dtype.size())?;
        } else if kind == JACOBIAN {
            let (h, w) = (o.shape[3], o.shape[4]);
            let t = if rec[1] == 0.0 { "f4" } else { "f8" };
            if n > 0 {
                let mut a = vec![Arg::P(out), Arg::L(n as u64), u(h), u(w)];
                a.extend([Arg::U(map as u32), Arg::D(p0), Arg::D(p1)]);
                dev.run(&format!("sk_jac_{t}"), n, &mut a)?;
            }
            plane = Some((t, h, w));
        } else if n > 0 && kind == GRID_KIND {
            let (t, cplx) = tag(rec);
            let mut a = [Arg::P(out), Arg::L(n as u64), Arg::U(cplx)];
            dev.run(&format!("sk_grid_{t}"), n, &mut a)?;
        } else if n > 0 && kind == DESIGN {
            let (t, cplx) = tag(rec);
            let mut a = [
                Arg::P(out),
                Arg::L(n as u64),
                u(rec[2] as usize),
                Arg::U(cplx),
            ];
            dev.run(&format!("sk_design_{t}"), n, &mut a)?;
        }
    }
    status(dev, (map, p0, p1, bound), plane, call, bufs)
}

/// One block over the plane's samples, one code per item.
fn status(
    dev: &Dev,
    (map, p0, p1, bound): (f64, f64, f64, f64),
    plane: Option<(&str, usize, usize)>,
    call: &Call,
    bufs: &Buffers,
) -> Result<()> {
    let Some((t, h, w)) = plane else {
        return Ok(());
    };
    let items = call.items.len();
    let mut a = [
        Arg::P(bufs.status),
        Arg::P(bufs.aux(items)),
        u(items),
        u(h),
        u(w),
        Arg::U(map as u32),
        Arg::D(p0),
        Arg::D(p1),
        Arg::D(bound),
    ];
    dev.l.run(&format!("sk_status_{t}"), (1, 1), 256, &mut a)
}
