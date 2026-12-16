//! The body of `OperatorConsistentAugmentation` (`transforms::device::operator`): source and
//! maps to canonical, inverse cuFFT, SENSE with its floor, the element, then per key the support,
//! `x' S'`, forward cuFFT and the noisy write-back; last the maps (and magnitude maps) in their
//! own layout. Workspace: the canonical grid twice (complex T), the maps twice, and per-pixel
//! den, x, x' and mask.

use super::{Buffers, Dev, SizeCtx, aligned};
use crate::backend::cuda::runtime::common::u;
use crate::backend::cuda::runtime::plan::{self, Precision};
use crate::backend::cuda::runtime::rt::Arg;
use crate::core::error::{Error, Result};
use crate::transforms::device::operator::HEAD;
use crate::transforms::device::{Call, Plan, batch};

struct Geo {
    double: bool,
    d: usize,
    c: usize,
    p: usize,
    r: usize,
    n1: usize,
    n2: usize,
    pe: usize,
    wide_maps: bool,
    magnitude: usize,
    keys: usize,
}

fn geo(p: &Plan) -> Result<Geo> {
    let v = p
        .params
        .get(..HEAD)
        .ok_or_else(|| Error::Value("malformed operator plan".into()))?;
    let u = |i: usize| v[i] as usize;
    Ok(Geo {
        double: v[0] == 1.0,
        d: u(1),
        c: u(2),
        p: u(3),
        r: u(4),
        n1: u(5),
        n2: u(6),
        pe: u(7),
        wide_maps: v[8] == 1.0,
        magnitude: u(9),
        keys: u(10),
    })
}

/// Offsets of `[grid, grid2, maps, maps2, den, x, xa, mask, floor, tables, work]` and the total.
fn layout(p: &Plan, b: usize, ordinal: i32) -> Result<([usize; 11], usize)> {
    let g = geo(p)?;
    let ts = if g.double { 8 } else { 4 };
    let ms = if g.wide_maps { 16 } else { 8 };
    let n = b * g.d * g.c * g.p * g.r;
    let px = b * g.d * g.p * g.r;
    let pr = if g.double {
        Precision::C128
    } else {
        Precision::C64
    };
    let work = plan::work_bytes_at(ordinal, &[g.p, g.r], b * g.d * g.c, pr)?;
    let sizes = [
        2 * ts * n,
        2 * ts * n,
        ms * n,
        ms * n,
        ts * px,
        2 * ts * px,
        2 * ts * px,
        ts * px,
        ts * b * g.d,
        p.tables.len(),
        work,
    ];
    let mut at = [0usize; 11];
    let mut o = 0;
    for (i, s) in sizes.iter().enumerate() {
        at[i] = o;
        o += aligned(*s);
    }
    Ok((at, o))
}

pub(super) fn bytes(p: &Plan, call: &Call, ctx: &SizeCtx) -> Result<usize> {
    Ok(layout(p, batch(call)?, ctx.ordinal)?.1)
}

pub(super) fn run(dev: &Dev, p: &Plan, call: &Call, bufs: &Buffers) -> Result<()> {
    let b = batch(call)?;
    let g = geo(p)?;
    let (at, _) = layout(p, b, dev.ordinal)?;
    let a = |i: usize| dev.at(at[i]);
    let (grid, grid2, mc, ma, den, x, xa, mask, floor, tab) =
        (a(0), a(1), a(2), a(3), a(4), a(5), a(6), a(7), a(8), a(9));
    let work = (a(10), layout(p, b, dev.ordinal)?.1 - at[10]);
    dev.l.upload(tab, &p.tables)?;
    let l = |v: usize| Arg::L(v as u64);
    let (t, mt) = (
        if g.double { "d" } else { "f" },
        if g.wide_maps { "c16" } else { "c8" },
    );
    let real = |v: f64| {
        if g.double {
            Arg::D(v)
        } else {
            Arg::F(v as f32)
        }
    };
    let prec = if g.double {
        Precision::C128
    } else {
        Precision::C64
    };
    let n = b * g.d * g.c * g.p * g.r;
    let pr = g.p * g.r;
    let px = b * g.d * pr;
    let planes = b * g.d * g.c;
    let geo_args =
        |v: &mut Vec<Arg>| v.extend([u(g.d), u(g.c), u(g.p), u(g.r), u(g.n1), u(g.n2), u(g.pe)]);
    let dt = |i: usize| {
        call.inputs
            .iter()
            .find(|(k, _)| *k == p.reads[i])
            .map(|(_, d)| d.dtype)
    };
    let src_tag = |i: usize| -> Result<&'static str> {
        use crate::core::dtype::DType;
        Ok(match (dt(i), g.double) {
            (Some(DType::F32), false) => "f4f",
            (Some(DType::F16), false) => "hf",
            (Some(DType::F64), false) => "f8f",
            (Some(DType::F32), true) => "f4d",
            (Some(DType::F64), true) => "f8d",
            (Some(DType::F16), true) => "hd",
            _ => return Err(Error::Value("operator: unserved key dtype".into())),
        })
    };
    let canon = |read: usize, dst: u64| -> Result<()> {
        let mut v = vec![Arg::P(bufs.inputs[read]), Arg::P(dst)];
        v.extend([
            u(g.d),
            u(g.c),
            u(g.p),
            u(g.r),
            u(g.n1),
            u(g.n2),
            u(g.pe),
            l(n),
        ]);
        dev.run(&format!("oc_canon_{}", src_tag(read)?), n, &mut v)
    };
    let scale = 1.0 / (pr as f64).sqrt();
    let centred = |inverse: bool| -> Result<()> {
        let mut v = [
            Arg::P(grid),
            Arg::P(grid2),
            u(g.p),
            u(g.r),
            real(1.0),
            u(0),
            l(n),
        ];
        dev.run(&format!("oc_shift_{t}"), n, &mut v)?;
        plan::fftn_of(
            &dev.l,
            dev.ordinal,
            &[g.p, g.r],
            planes,
            (grid2, grid2),
            work,
            (inverse, prec),
        )?;
        let mut v = [
            Arg::P(grid2),
            Arg::P(grid),
            u(g.p),
            u(g.r),
            real(scale),
            u(1),
            l(n),
        ];
        dev.run(&format!("oc_shift_{t}"), n, &mut v)
    };
    // Source image and maps, canonical.
    canon(0, grid)?;
    let mut v = vec![Arg::P(bufs.inputs[1]), Arg::P(mc)];
    geo_args(&mut v);
    v.extend([u(0), l(n)]);
    dev.run(&format!("oc_maps_{mt}"), n, &mut v)?;
    centred(true)?;
    // SENSE with the floor.
    let mut v = [Arg::P(grid), Arg::P(mc), Arg::P(den), u(g.c), l(pr), l(px)];
    dev.run(&format!("oc_den_{t}{mt}"), px, &mut v)?;
    let tiny = if g.double {
        f64::MIN_POSITIVE
    } else {
        f64::from(f32::MIN_POSITIVE)
    };
    let frac = p.params[11];
    let slices = u32::try_from(b * g.d).map_err(|_| Error::Unsupported("slices".into()))?;
    let mut v = [Arg::P(den), Arg::P(floor), l(pr), real(frac), real(tiny)];
    dev.l
        .run(&format!("oc_floor_{t}"), (slices, 1), 256, &mut v)?;
    let mut v = [
        Arg::P(grid),
        Arg::P(mc),
        Arg::P(floor),
        Arg::P(x),
        u(g.c),
        l(pr),
        l(px),
    ];
    dev.run(&format!("oc_sense_{t}{mt}"), px, &mut v)?;
    // The element on the maps and on x.
    let el = tab + p.params[13] as u64;
    let mut v = [
        Arg::P(mc),
        Arg::P(ma),
        Arg::P(el),
        u(g.d),
        u(g.c),
        u(g.p),
        u(g.r),
        l(n),
    ];
    dev.run(&format!("oc_elem_{mt}"), n, &mut v)?;
    let zt = if g.double { "c16" } else { "c8" };
    let mut v = [
        Arg::P(x),
        Arg::P(xa),
        Arg::P(el),
        u(g.d),
        u(1),
        u(g.p),
        u(g.r),
        l(px),
    ];
    dev.run(&format!("oc_elem_{zt}"), px, &mut v)?;
    // Each key.
    let seeds = tab + p.params[14] as u64;
    for (k, job) in p.params[HEAD..].chunks(3).enumerate().take(g.keys) {
        let [read, out, code] = [job[0] as usize, job[1] as usize, job[2] as usize];
        canon(read, grid)?;
        dev.run(
            &format!("oc_support_{t}"),
            px,
            &mut [Arg::P(grid), Arg::P(mask), u(g.c), l(pr), l(px)],
        )?;
        dev.run(
            &format!("oc_prod_{t}{mt}"),
            n,
            &mut [Arg::P(xa), Arg::P(ma), Arg::P(grid), u(g.c), l(pr), l(n)],
        )?;
        centred(false)?;
        let tag = match (g.double, code) {
            (false, 0) => "ff",
            (false, 1) => "fd",
            (false, _) => "fh",
            (true, 0) => "df",
            (true, 1) => "dd",
            _ => "dh",
        };
        let mut v = vec![
            Arg::P(grid),
            Arg::P(mask),
            Arg::P(tab),
            Arg::P(seeds),
            Arg::P(bufs.outputs[out]),
            Arg::D(p.params[12]),
        ];
        geo_args(&mut v);
        v.extend([u(k), u(g.keys), l(px)]);
        dev.run(&format!("oc_out_{tag}"), px, &mut v)?;
    }
    // The maps back in their layout, and the magnitude maps.
    let maps_out = bufs.outputs[g.keys];
    let mut v = vec![Arg::P(ma), Arg::P(maps_out)];
    geo_args(&mut v);
    v.extend([u(1), l(n)]);
    dev.run(&format!("oc_maps_{mt}"), n, &mut v)?;
    match g.magnitude {
        1 => {
            let mut v = vec![Arg::P(ma), Arg::P(bufs.outputs[g.keys + 1])];
            geo_args(&mut v);
            v.extend([u(1), l(n)]);
            dev.run(&format!("oc_maps_{mt}"), n, &mut v)
        }
        2 => {
            let mut v = vec![Arg::P(ma), Arg::P(bufs.outputs[g.keys + 1])];
            geo_args(&mut v);
            v.push(l(n));
            dev.run(&format!("oc_mag_{mt}"), n, &mut v)
        }
        _ => Ok(()),
    }
}
