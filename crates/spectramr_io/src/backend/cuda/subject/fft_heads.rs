//! The body of `PhysicsSynchronization` / `ScoutAcquisitionTransform`
//! (`transforms::device::fft_heads`): per job, pack, cuFFT, and read back; the workspace holds
//! the largest job's grids and the cuFFT work area.

use super::{Buffers, Dev, SizeCtx, aligned};
use crate::backend::cuda::runtime::common::u;
use crate::backend::cuda::runtime::plan::{self, Precision};
use crate::backend::cuda::runtime::rt::Arg;
use crate::core::error::{Error, Result};
use crate::transforms::device::fft_heads::PARAMS;
use crate::transforms::device::{Call, Plan};

const BLOCK: u32 = 256;
const SRC: [&str; 8] = ["c8", "c16", "f4", "f8", "u1", "i2", "u2", "i4"];

fn jobs(p: &Plan) -> Vec<[usize; PARAMS]> {
    p.params
        .as_chunks::<PARAMS>()
        .0
        .iter()
        .map(|c| std::array::from_fn(|i| c[i] as usize))
        .collect()
}

/// `(grid bytes, cuFFT work bytes)` of the largest transforming job.
fn sizes(p: &Plan, ordinal: i32) -> Result<(usize, usize)> {
    let (mut grid, mut work) = (0, 0);
    for j in jobs(p).iter().filter(|j| j[0] != 1) {
        let (wide, planes, h, w, d) = (j[4] == 1, j[5], j[6], j[7], j[8]);
        let pr = if wide {
            Precision::C128
        } else {
            Precision::C64
        };
        grid = grid.max(aligned(planes * d * h * w * if wide { 16 } else { 8 }));
        work = work.max(plan::work_bytes_at(ordinal, &[h, w], planes * d, pr)?);
    }
    Ok((grid, work))
}

pub(super) fn bytes(p: &Plan, _: &Call, ctx: &SizeCtx) -> Result<usize> {
    let (grid, work) = sizes(p, ctx.ordinal)?;
    Ok(grid + aligned(work))
}

fn grid(n: usize) -> Result<(u32, u32)> {
    u32::try_from(n.div_ceil(BLOCK as usize))
        .map(|x| (x, 1))
        .map_err(|_| Error::Unsupported(format!("{n} threads in one launch")))
}

pub(super) fn run(dev: &Dev, p: &Plan, _: &Call, bufs: &Buffers) -> Result<()> {
    let (gbytes, wbytes) = sizes(p, dev.ordinal)?;
    let (z, work) = (dev.at(0), (dev.at(gbytes), wbytes));
    for j in jobs(p) {
        let [
            mode,
            read,
            out,
            code,
            wide,
            planes,
            h,
            w,
            d,
            x0,
            y0,
            sx,
            sy,
            size,
        ] = j;
        let (x, o) = (bufs.inputs[read], bufs.outputs[out]);
        let n = planes * h * w * d;
        if mode == 1 {
            let mut a = [
                Arg::P(x),
                Arg::P(o),
                u(h),
                u(w),
                u(d),
                u(x0),
                u(y0),
                u(sx),
                u(sy),
                Arg::L(n as u64),
            ];
            dev.l
                .run(&format!("fh_cut{size}"), grid(n)?, BLOCK, &mut a)?;
            continue;
        }
        let (zt, pr) = if wide == 1 {
            ("c16", Precision::C128)
        } else {
            ("c8", Precision::C64)
        };
        let s = 1.0 / ((h * w) as f64).sqrt();
        let real = |v: f64| {
            if wide == 1 {
                Arg::D(v)
            } else {
                Arg::F(v as f32)
            }
        };
        let mut a = [Arg::P(x), Arg::P(z), u(h), u(w), u(d), Arg::L(n as u64)];
        dev.l
            .run(&format!("fh_pack_{}", SRC[code]), grid(n)?, BLOCK, &mut a)?;
        plan::fftn_of(
            &dev.l,
            dev.ordinal,
            &[h, w],
            planes * d,
            (z, z),
            work,
            (false, pr),
        )?;
        if mode == 0 {
            let c = bufs_c(p)?;
            let mut a = [
                Arg::P(z),
                Arg::P(o),
                u(c),
                u(h),
                u(w),
                u(d),
                real(s),
                Arg::L(n as u64),
            ];
            dev.l
                .run(&format!("fh_stack_{zt}"), grid(n)?, BLOCK, &mut a)?;
            continue;
        }
        let mut a = [
            Arg::P(z),
            u(h),
            u(w),
            u(x0),
            u(y0),
            u(sx),
            u(sy),
            real(s),
            Arg::L(n as u64),
        ];
        dev.l
            .run(&format!("fh_window_{zt}"), grid(n)?, BLOCK, &mut a)?;
        plan::fftn_of(
            &dev.l,
            dev.ordinal,
            &[h, w],
            planes * d,
            (z, z),
            work,
            (true, pr),
        )?;
        let mut a = [
            Arg::P(z),
            Arg::P(o),
            u(h),
            u(w),
            u(d),
            real(s),
            Arg::L(n as u64),
        ];
        dev.l
            .run(&format!("fh_unpack_{zt}"), grid(n)?, BLOCK, &mut a)?;
    }
    Ok(())
}

/// The sync output's coil count: half its channels.
fn bufs_c(p: &Plan) -> Result<usize> {
    p.outputs
        .first()
        .and_then(|o| o.shape.get(1))
        .map(|c| c / 2)
        .ok_or_else(|| Error::Value("PhysicsSynchronization plan without its output".into()))
}
