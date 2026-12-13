//! The body of `KSpaceNormalizationTransform` (`transforms::device::kspace_norm`): each scale job
//! writes its keys, selects the two torch ranks per item (`runtime/select.cu`) and writes the
//! clamped scale; then each image is divided (and log-rescaled). Workspace: the jobs' dims, the
//! keys, the selection state, the `kspace_source` scales, and for an image-domain scale the
//! complex64 planes and the cuFFT work area.

use super::{Buffers, Dev, SizeCtx, aligned};
use crate::backend::cuda::runtime::common::{BLOCK, u as sz};
use crate::backend::cuda::runtime::plan::{self, Precision};
use crate::backend::cuda::runtime::rt::Arg;
use crate::core::error::{Error, Result};
use crate::transforms::device::kspace_norm::{Job, Norm};
use crate::transforms::device::{Call, Plan};

struct Parts {
    b: usize,
    eps: f64,
    jobs: Vec<Job>,
    norms: Vec<Norm>,
}

fn parts(p: &Plan) -> Parts {
    let (j, n) = (p.params[2] as usize, p.params[3] as usize);
    let at = |i: usize, len: usize| 4 + i * len;
    Parts {
        b: p.params[0] as usize,
        eps: p.params[1],
        jobs: (0..j)
            .map(|i| Job::get(&p.params[at(i, Job::LEN)..]))
            .collect(),
        norms: (0..n)
            .map(|i| Norm::get(&p.params[4 + j * Job::LEN + i * Norm::LEN..]))
            .collect(),
    }
}

/// Offsets: dims, keys, state, hist, source scales, planes, fft work; then the total.
struct Layout {
    dims: usize,
    keys: usize,
    state: usize,
    hist: usize,
    src: usize,
    z: usize,
    fft: usize,
    work: usize,
    total: usize,
}

fn layout(q: &Parts, ordinal: i32) -> Result<Layout> {
    let b = q.b;
    let m = q.jobs.iter().map(|j| j.m).max().unwrap_or(0);
    let mut planes = 0;
    let mut work = 0;
    for j in q.jobs.iter().filter(|j| j.image) {
        let n = b * j.c * j.s;
        planes = planes.max(n * j.h * j.w * 8);
        work = work.max(plan::work_bytes_at(
            ordinal,
            &[j.h, j.w],
            n,
            Precision::C64,
        )?);
    }
    let mut at = 0;
    let mut take = |bytes: usize| {
        let o = at;
        at += aligned(bytes);
        o
    };
    let l = Layout {
        dims: take(64 * q.jobs.len()),
        keys: take(4 * b * m),
        state: take(20 * b),
        hist: take(2048 * b),
        src: take(4 * b),
        z: take(planes),
        fft: take(work),
        work,
        total: 0,
    };
    Ok(Layout { total: at, ..l })
}

pub(super) fn bytes(p: &Plan, _call: &Call, ctx: &SizeCtx) -> Result<usize> {
    if p.params.is_empty() {
        return Ok(0);
    }
    Ok(layout(&parts(p), ctx.ordinal)?.total)
}

fn keys(dev: &Dev, j: &Job, q: &Parts, l: &Layout, dims: u64, x: u64) -> Result<()> {
    let (b, keys) = (q.b, dev.at(l.keys));
    let total = b * j.m;
    if j.image {
        let tag = ["f4", "f8", "c8"][j.dt];
        let z = dev.at(l.z);
        let n = b * j.c * j.s;
        let mut a = [Arg::P(x), Arg::P(z), Arg::P(dims), Arg::L(b as u64)];
        dev.run(&format!("kn_ipack_{tag}"), n * j.h * j.w, &mut a)?;
        let fft = (dev.at(l.fft), l.work);
        let pr = (true, Precision::C64);
        plan::fftn_of(&dev.l, dev.ordinal, &[j.h, j.w], n, (z, z), fft, pr)?;
        let inv = (1.0 / ((j.h * j.w) as f64).sqrt()) as f32;
        let mut a = [
            Arg::P(z),
            Arg::P(dims),
            Arg::F(inv),
            Arg::F(q.eps as f32),
            Arg::L(j.step as u64),
            Arg::L(j.m as u64),
            Arg::L(b as u64),
            Arg::P(keys),
        ];
        return dev.run("kn_rss", total, &mut a);
    }
    let (n, step, m, bb) = (j.n as u64, j.step as u64, j.m as u64, b as u64);
    match j.dt {
        0 | 1 => {
            let e = if j.dt == 0 {
                Arg::F(q.eps as f32)
            } else {
                Arg::D(q.eps)
            };
            let mut a = [
                Arg::P(x),
                Arg::L(n),
                Arg::U(j.mode as u32),
                Arg::L(j.post as u64),
                Arg::P(dims),
                e,
                Arg::L(step),
                Arg::L(m),
                Arg::L(bb),
                Arg::P(keys),
            ];
            dev.run(["kn_pkeys_f4", "kn_pkeys_f8"][j.dt], total, &mut a)
        }
        _ => {
            let mut a = [
                Arg::P(x),
                Arg::L(n),
                Arg::P(dims),
                Arg::L(step),
                Arg::L(m),
                Arg::L(bb),
                Arg::P(keys),
            ];
            dev.run(["kn_pkeys_c8", "kn_pkeys_c16"][j.dt - 2], total, &mut a)
        }
    }
}

fn select(dev: &Dev, j: &Job, q: &Parts, l: &Layout, scale: u64) -> Result<()> {
    let (b, st, hist) = (q.b, dev.at(l.state), dev.at(l.hist));
    let mut a = [Arg::P(st), Arg::P(hist), sz(b), sz(j.lo), sz(j.hi)];
    dev.run("q_init", 512 * b, &mut a)?;
    let blocks = (j.m.div_ceil(BLOCK as usize * 8).clamp(1, 120)) as u32;
    for shift in [24u32, 16, 8, 0] {
        let mut a = [
            Arg::P(dev.at(l.keys)),
            sz(j.m),
            Arg::U(shift),
            Arg::P(st),
            Arg::P(hist),
        ];
        dev.l.run("q_hist", (blocks, b as u32), BLOCK, &mut a)?;
        let mut a = [Arg::P(hist), Arg::P(st), sz(b), Arg::U(shift)];
        dev.run("q_pick", 2 * b, &mut a)?;
    }
    let mut a = [
        Arg::P(st),
        sz(b),
        Arg::F(j.wt),
        Arg::F(q.eps as f32),
        Arg::P(scale),
    ];
    dev.run("kn_level", b, &mut a)
}

pub(super) fn run(dev: &Dev, p: &Plan, _call: &Call, bufs: &Buffers) -> Result<()> {
    if p.params.is_empty() {
        return Ok(());
    }
    let q = parts(p);
    let l = layout(&q, dev.ordinal)?;
    let mut dims: Vec<u64> = Vec::with_capacity(8 * q.jobs.len());
    for j in &q.jobs {
        let d = if j.image {
            [j.c, j.h, j.w, j.s, j.k[0], j.k[1], j.k[2], j.k[3]]
        } else {
            [j.a, j.d1, j.d2, j.r, j.s1, j.s2, j.c1, j.c2]
        };
        dims.extend(d.iter().map(|&v| v as u64));
    }
    dev.l.upload(dev.at(l.dims), &dims)?;
    let ks = *(bufs.outputs.last()).ok_or_else(|| {
        Error::Value("KSpaceNormalizationTransform: no kspace_scale output".into())
    })?;
    let slots = [ks, dev.at(l.src)];
    for (i, j) in q.jobs.iter().enumerate() {
        let d = dev.at(l.dims + 64 * i);
        keys(dev, j, &q, &l, d, bufs.inputs[j.read])?;
        select(dev, j, &q, &l, slots[j.slot])?;
    }
    let bb = q.b as u64;
    for nm in &q.norms {
        let (x, out, sc) = (bufs.inputs[nm.read], bufs.outputs[nm.out], slots[nm.slot]);
        let (tag, e) = match nm.dt % 2 {
            0 => ("f4", Arg::F(q.eps as f32)),
            _ => ("f8", Arg::D(q.eps)),
        };
        if nm.dt >= 2 {
            let mut a = [
                Arg::P(x),
                Arg::P(out),
                Arg::P(sc),
                Arg::L(nm.n as u64),
                Arg::U(u32::from(nm.log)),
                e,
                Arg::L(bb),
            ];
            dev.run(&format!("kn_cmul_{tag}"), q.b * nm.n, &mut a)?;
        } else if nm.log {
            let mut a = [
                Arg::P(x),
                Arg::P(out),
                Arg::P(sc),
                Arg::L(nm.pre as u64),
                Arg::L(nm.post as u64),
                e,
                Arg::L(bb),
            ];
            dev.run(&format!("kn_divlog_{tag}"), q.b * nm.pre * nm.post, &mut a)?;
        } else {
            let mut a = [
                Arg::P(x),
                Arg::P(out),
                Arg::P(sc),
                Arg::L(nm.n as u64),
                Arg::L(bb),
            ];
            dev.run(&format!("kn_div_{tag}"), q.b * nm.n, &mut a)?;
        }
    }
    Ok(())
}
