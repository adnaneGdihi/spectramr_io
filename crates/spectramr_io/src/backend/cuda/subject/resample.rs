//! The body of `Resample` and `Resize` (`transforms::device::resample`): per resampled image an
//! antialiasing smooth (`aa_pass_<pixel>`) and a B-spline prefilter (`bs_lift`, `bs_line`) when
//! the plan asks, the scanline ends (`rs_lines`) and the typed sample (`rs_sample_<pixel>` or
//! `rs_bspline_<pixel>`) of the transforms module, then the host-computed output affines copied
//! over `<key>.affine`. A `Resize` fix-up (params past `RS_PARAMS n`) resamples into a workspace
//! copy and gathers it to the target shape with `CropOrPad`'s gather. Workspace: the tables, 48
//! bytes per output scanline of the widest image, the fix-up copy, the smoothing buffers and the
//! B-spline coefficients, each sized for the largest image that needs it.

use super::crop_pad::gather;
use super::{Buffers, Dev, SizeCtx, aligned};
use crate::backend::cuda::runtime::common::u;
use crate::backend::cuda::runtime::rt::{Arg, Launch};
use crate::backend::cuda::transforms::{bs_prefilter, lanec, rs_pass};
use crate::core::error::{Error, Result};
use crate::kernels::conv::recursive::PASSES;
use crate::transforms::device::resample::{RS_PARAMS, pixel_tag};
use crate::transforms::device::{Call, Plan, batch, image5, input};

const PARAMS: usize = RS_PARAMS;

fn per_image(p: &Plan) -> std::slice::Chunks<'_, f64> {
    p.params[..PARAMS * p.reads.len()].chunks(PARAMS)
}

fn lines(p: &Plan, b: usize) -> usize {
    let most = per_image(p).map(|q| q[6] as usize).max();
    48 * b * most.unwrap_or(0)
}

/// The fix-up's `[maps, fill, x, y, z]`, when the plan has one.
fn fix_up(p: &Plan) -> Option<[usize; 5]> {
    let q = p.params.get(PARAMS * p.reads.len()..)?;
    (q.len() == 5).then(|| [0, 1, 2, 3, 4].map(|i| q[i] as usize))
}

/// The voxels (`B C X Y Z`) of the largest input whose params pass `pick`: antialiased inputs
/// take two float32 smoothing copies and a float64 one, B-spline inputs a float64 coefficient
/// copy.
fn most_voxels(p: &Plan, call: &Call, pick: fn(&[f64]) -> bool) -> Result<usize> {
    let mut most = 0;
    for (key, _) in p.reads.iter().zip(per_image(p)).filter(|(_, q)| pick(q)) {
        let [b, c, x, y, z] = image5(call.name, key, input(call, key)?)?;
        most = most.max(b * c * x * y * z);
    }
    Ok(most)
}

/// The largest resampled copy a fix-up stages, in bytes.
fn copy_bytes(p: &Plan, call: &Call) -> Result<usize> {
    if fix_up(p).is_none() {
        return Ok(0);
    }
    let mut most = 0;
    for (key, q) in p.reads.iter().zip(per_image(p)) {
        let t = input(call, key)?;
        let [b, c, ..] = image5(call.name, key, t)?;
        most = most.max(b * c * q[3] as usize * q[4] as usize * q[5] as usize * t.dtype.size());
    }
    Ok(most)
}

pub(super) fn bytes(p: &Plan, call: &Call, _: &SizeCtx) -> Result<usize> {
    let ws = aligned(p.tables.len()) + aligned(lines(p, batch(call)?));
    let v = most_voxels(p, call, |q| q[7] >= 0.0)?;
    let bs = most_voxels(p, call, |q| q[2] == 2.0)?;
    let smooth = 2 * aligned(4 * v) + aligned(8 * v);
    Ok(ws + aligned(copy_bytes(p, call)?) + smooth + aligned(8 * bs))
}

pub(super) fn run(dev: &Dev, p: &Plan, call: &Call, bufs: &Buffers) -> Result<()> {
    let b = batch(call)?;
    let tab = dev.at(0);
    dev.l.upload(tab, &p.tables)?;
    let ln = dev.at(aligned(p.tables.len()));
    let copy = dev.at(aligned(p.tables.len()) + aligned(lines(p, b)));
    let v = most_voxels(p, call, |q| q[7] >= 0.0)?;
    let sm = copy + aligned(copy_bytes(p, call)?) as u64;
    let coef = sm + (2 * aligned(4 * v) + aligned(8 * v)) as u64;
    let bufs3 = (
        sm,
        sm + aligned(4 * v) as u64,
        sm + 2 * aligned(4 * v) as u64,
    );
    let c0 = Launch::new(&lanec::MODULE, dev.ordinal, dev.l.stream())?;
    for (j, (key, q)) in p.reads.iter().zip(per_image(p)).enumerate() {
        let t = input(call, key)?;
        let c = image5(call.name, key, t)?[1];
        let [rows, aff, mode, ox, oy, oz, plane] = [0, 1, 2, 3, 4, 5, 6].map(|i| q[i] as usize);
        let mut kernel = pixel_tag(t.dtype)?;
        let mut x = bufs.inputs[j];
        if q[7] >= 0.0 {
            let d = image5(call.name, key, t)?;
            smooth(
                &c0,
                (x, t.dtype),
                bufs3,
                tab + q[7] as u64,
                [b, c, d[2], d[3], d[4]],
            )?;
            (x, kernel) = (bufs3.0, "rs_sample");
        }
        let bs = kernel.replace("rs_sample", "rs_bspline");
        if mode == 2 {
            let d = image5(call.name, key, t)?;
            let lift = kernel.replace("rs_sample", "bs_lift");
            bs_prefilter((&c0, &lift), x, coef, [b, c, d[2], d[3], d[4]])?;
            (x, kernel) = (coef, bs.as_str());
        }
        let fix = fix_up(p);
        let io = (
            x,
            if fix.is_some() {
                copy
            } else {
                bufs.outputs[2 * j]
            },
        );
        let g = (tab + rows as u64, ln);
        rs_pass((&c0, kernel), io, g, [b, c, plane, ox * oy * oz], mode == 1)?;
        if let Some([maps, fill, sx, sy, sz]) = fix {
            let (m, f) = (tab + maps as u64, tab + fill as u64);
            let d = [b, c, ox, oy, oz, c];
            let o = (copy, bufs.outputs[2 * j]);
            gather(
                (dev, call.name),
                o,
                (m, 0, f),
                d,
                [sx, sy, sz],
                t.dtype.size(),
            )?;
        }
        let out = *bufs
            .outputs
            .get(2 * j + 1)
            .ok_or_else(|| Error::Value(format!("{}: no affine output for {key}", call.name)))?;
        dev.l.copy(out, tab + aff as u64, 128 * b)?;
    }
    Ok(())
}

/// The three recursive-Gaussian passes of `x` (`[b, c, X, Y, Z]`): `x -> a -> b2 -> a`, the
/// causal pass in `acc`; coefficients at `f`, 60 float64 per item.
fn smooth(
    c0: &Launch,
    (x, dt): (u64, crate::core::dtype::DType),
    (a, b2, acc): (u64, u64, u64),
    f: u64,
    [b, c, nx, ny, nz]: [usize; 5],
) -> Result<()> {
    let tag = pixel_tag(dt)?.replace("rs_sample", "aa_pass");
    let size = [nx, ny, nz];
    let vox = nx * ny * nz;
    let steps = [(x, a, tag.as_str()), (a, b2, "aa_pass"), (b2, a, "aa_pass")];
    for (k, (axis, (src, dst, kernel))) in PASSES.into_iter().zip(steps).enumerate() {
        let (n, st) = (size[axis], size[axis + 1..].iter().product::<usize>());
        let lines = vox / n;
        let blocks = u32::try_from(lines.div_ceil(128)).ok();
        let rows = u32::try_from(b * c).ok().filter(|&r| r < 65536);
        let (Some(blocks), Some(rows)) = (blocks, rows) else {
            return Err(Error::Unsupported(format!(
                "{lines} lines by {} rows",
                b * c
            )));
        };
        let mut args = [
            Arg::P(src),
            Arg::P(dst),
            Arg::P(acc),
            Arg::P(f + 160 * k as u64),
            u(c),
            Arg::L(vox as u64),
            Arg::L(n as u64),
            Arg::L(st as u64),
            Arg::L(lines as u64),
            Arg::U(60),
        ];
        c0.run(kernel, (blocks.max(1), rows), 128, &mut args)?;
    }
    Ok(())
}
