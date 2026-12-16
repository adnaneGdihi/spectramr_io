//! `RandomAnisotropy` on the device from each item's recorded draw: the downsampled spacing
//! (`target`, the twin's `Resample` record) and the image `affine` (identity when absent). Pass 1
//! resamples nearest onto the spacing reference (`spacing_reference`), pass 2 back onto the
//! item's own grid with the stage's interpolation, both through `interp/run.rs`'s scanlines with
//! the identity map and default 0 (`rs_lines`, `rs_sample`): bitwise the host's two `Resample`
//! steps. The intermediate volumes (one size per item) live in the caller's workspace. B-spline
//! interpolation is refused by name until the prefilter of `affine.rs` takes per-item sizes.

use super::common::{aligned, build_opts, u};
use super::elastic::split_affine;
use super::gauss::split_triple;
use super::{Call, Dev};
use crate::backend::cuda::runtime::rt::{Arg, Launch};
use crate::core::error::{Error, Result};
use crate::kernels::interp::prefilter::{TOLERANCE, pole};
use crate::kernels::interp::{Interp, interp_of};
use crate::sample::itk_grid::{affine_of, grid_of, spacing_reference};
use crate::transforms::stage::resample::RandomAnisotropy;

use crate::transforms::device::resample::{RS_ROW as RG, row};

struct Plan {
    /// Pass 1 rows, then pass 2 rows.
    rows: Vec<f64>,
    linear: bool,
    /// Floats of all intermediate volumes, scanlines of each pass, the largest volume and plane.
    mid: usize,
    lines: [usize; 2],
    most: [usize; 2],
}

fn plan(call: &Call) -> Result<Plan> {
    let [b, c, nx, ny, nz] = call.shape;
    let size = [nx, ny, nz];
    let (mut one, mut two, mut lin) = (Vec::new(), Vec::new(), Vec::new());
    let (mut mid, mut lines, mut most) = (0usize, [0usize; 2], [0usize; 2]);
    for (k, item) in call.items.iter().enumerate().take(b) {
        let (opts, a) = split_affine(item)?;
        let (opts, target) = split_triple(&opts, "target")?;
        let target = target.ok_or_else(|| {
            Error::Value("RandomAnisotropy on the device takes each item's recorded target".into())
        })?;
        let st = build_opts::<RandomAnisotropy>(opts)?;
        lin.push(match interp_of(&st.image_interp)? {
            Interp::Nearest => false,
            Interp::Linear => true,
            Interp::BSpline => {
                return Err(Error::Unsupported(
                    "RandomAnisotropy with B-spline interpolation has no CUDA stage yet".into(),
                ));
            }
        });
        let src = grid_of(&a, size);
        let low = spacing_reference(&src, target)?;
        // Pass 2 reads the intermediate through its RAS affine, as the host's second Resample does.
        let back = grid_of(&affine_of(&low), low.size);
        let (sm, lm, bm) = (src.maps()?, low.maps()?, back.maps()?);
        let vol = lm.size.iter().product::<usize>();
        let plane = lm.size[1] * lm.size[2];
        row(&mut one, &lm, &sm, [k * c * nx * ny * nz, mid, lines[0]]);
        row(&mut two, &sm, &bm, [mid, k * c * nx * ny * nz, lines[1]]);
        mid += c * vol;
        lines[0] += plane;
        lines[1] += ny * nz;
        most[0] = most[0].max(vol);
        most[1] = most[1].max(plane);
    }
    one.extend(two);
    let linear = super::common::same(&lin, "the image interpolation")?;
    Ok(Plan {
        rows: one,
        linear,
        mid,
        lines,
        most,
    })
}

pub(super) fn table_bytes(call: &Call) -> Result<usize> {
    let p = plan(call)?;
    Ok(aligned(8 * p.rows.len())
        + aligned(4 * p.mid)
        + aligned(48 * p.lines[0])
        + aligned(48 * p.lines[1]))
}

fn blocks(n: usize) -> Result<u32> {
    u32::try_from(n.div_ceil(256).max(1))
        .map_err(|_| Error::Unsupported(format!("{n} voxels exceed one launch")))
}

/// One resampling pass over `b` items of `c` channels; `plane` and `vol` bound the output sizes.
/// `kernel` is `rs_sample` (float32) or a typed `rs_sample_<tag>`.
pub(crate) fn pass(
    (c0, kernel): (&Launch, &str),
    (x, out): (u64, u64),
    (g, lines): (u64, u64),
    [b, c, plane, vol]: [usize; 4],
    linear: bool,
) -> Result<()> {
    let mut a = [Arg::P(g), u(b), Arg::L(plane as u64), Arg::P(lines)];
    c0.run("rs_lines", (blocks(plane)?, b as u32), 256, &mut a)?;
    let mut a = [
        Arg::P(x),
        Arg::P(out),
        Arg::P(g),
        Arg::P(lines),
        u(c),
        u(usize::from(linear)),
    ];
    c0.run(kernel, (blocks(vol)?, b as u32), 256, &mut a)
}

/// One image's resampling, the body `Resample` and the `resample:grid` binding share: the
/// B-spline prefilter into `coef` when `mode` is 2, then `pass` (`mode` 0 nearest, 1 linear).
/// `kernel` is the pixel's `rs_sample` tag; `shape` is the input `[b, c, X, Y, Z]`.
pub(crate) fn sample(
    (c0, kernel): (&Launch, &str),
    mode: usize,
    (x, out, coef): (u64, u64, u64),
    g: (u64, u64),
    shape: [usize; 5],
    [plane, vol]: [usize; 2],
) -> Result<()> {
    let [b, c, ..] = shape;
    if mode != 2 {
        return pass((c0, kernel), (x, out), g, [b, c, plane, vol], mode == 1);
    }
    bs_prefilter(
        (c0, &kernel.replace("rs_sample", "bs_lift")),
        x,
        coef,
        shape,
    )?;
    let bs = kernel.replace("rs_sample", "rs_bspline");
    pass((c0, &bs), (coef, out), g, [b, c, plane, vol], false)
}

/// `prefilter::coefficients` of every channel of `x` (`[b, c, X, Y, Z]`) into float64 `coef`:
/// `lift` (`bs_lift` or a typed `bs_lift_<tag>`) then one `bs_line` pass per axis longer than 1.
pub(crate) fn bs_prefilter(
    (c0, lift): (&Launch, &str),
    x: u64,
    coef: u64,
    shape: [usize; 5],
) -> Result<()> {
    let n: usize = shape.iter().product();
    let mut a = [Arg::P(x), Arg::P(coef), Arg::L(n as u64)];
    c0.run(lift, (blocks(n)?, 1), 256, &mut a)?;
    let z = pole();
    let horizon = (TOLERANCE.ln() / z.abs().ln()).ceil() as usize;
    let size = [shape[2], shape[3], shape[4]];
    for axis in 0..3 {
        let len = size[axis];
        if len == 1 {
            continue;
        }
        let inner: usize = size[axis + 1..].iter().product();
        let lines = n / len;
        let mut a = [
            Arg::P(coef),
            Arg::L(lines as u64),
            u(len),
            Arg::L(inner as u64),
            Arg::D(z),
            u(horizon.min(u32::MAX as usize)),
            Arg::D(z.powf((len - 1) as f64)),
        ];
        c0.run("bs_line", (blocks(lines)?, 1), 256, &mut a)?;
    }
    Ok(())
}

pub(super) fn anisotropy(dev: &Dev, call: &Call, (x, out): (u64, u64)) -> Result<()> {
    let p = plan(call)?;
    let [b, c, nx, ny, nz] = call.shape;
    let mut sc = super::intensity::scratch(dev);
    let g = super::intensity::up(dev, &mut sc, &p.rows)?;
    let low = sc.take(4 * p.mid)?;
    let l1 = sc.take(48 * p.lines[0])?;
    let l2 = sc.take(48 * p.lines[1])?;
    let f32s = (&dev.c, "rs_sample");
    pass(f32s, (x, low), (g, l1), [b, c, p.most[1], p.most[0]], false)?;
    let g2 = g + (8 * RG * b) as u64;
    pass(
        f32s,
        (low, out),
        (g2, l2),
        [b, c, ny * nz, nx * ny * nz],
        p.linear,
    )
}
