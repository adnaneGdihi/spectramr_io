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
use crate::backend::cuda::runtime::rt::Arg;
use crate::core::error::{Error, Result};
use crate::kernels::interp::grid::Maps;
use crate::kernels::interp::{Interp, interp_of};
use crate::sample::itk_grid::{affine_of, grid_of, spacing_reference};
use crate::transforms::stage::resample::RandomAnisotropy;

const RG: usize = 33;

struct Plan {
    /// Pass 1 rows, then pass 2 rows.
    rows: Vec<f64>,
    linear: bool,
    /// Floats of all intermediate volumes, scanlines of each pass, the largest volume and plane.
    mid: usize,
    lines: [usize; 2],
    most: [usize; 2],
}

fn row(g: &mut Vec<f64>, out: &Maps, inp: &Maps, off: [usize; 3]) {
    g.extend(out.origin);
    g.extend(out.to_point.iter().flatten());
    g.extend(inp.origin);
    g.extend(inp.to_index.iter().flatten());
    g.extend(inp.size.map(|v| v as f64));
    g.extend(out.size.map(|v| v as f64));
    g.extend(off.map(|v| v as f64));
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
fn pass(
    dev: &Dev,
    (x, out): (u64, u64),
    (g, lines): (u64, u64),
    [b, c, plane, vol]: [usize; 4],
    linear: bool,
) -> Result<()> {
    let mut a = [Arg::P(g), u(b), Arg::L(plane as u64), Arg::P(lines)];
    dev.c
        .run("rs_lines", (blocks(plane)?, b as u32), 256, &mut a)?;
    let mut a = [
        Arg::P(x),
        Arg::P(out),
        Arg::P(g),
        Arg::P(lines),
        u(c),
        u(usize::from(linear)),
    ];
    dev.c
        .run("rs_sample", (blocks(vol)?, b as u32), 256, &mut a)
}

pub(super) fn anisotropy(dev: &Dev, call: &Call, (x, out): (u64, u64)) -> Result<()> {
    let p = plan(call)?;
    let [b, c, nx, ny, nz] = call.shape;
    let mut sc = super::intensity::scratch(dev);
    let g = super::intensity::up(dev, &mut sc, &p.rows)?;
    let low = sc.take(4 * p.mid)?;
    let l1 = sc.take(48 * p.lines[0])?;
    let l2 = sc.take(48 * p.lines[1])?;
    pass(dev, (x, low), (g, l1), [b, c, p.most[1], p.most[0]], false)?;
    let g2 = g + (8 * RG * b) as u64;
    pass(
        dev,
        (low, out),
        (g2, l2),
        [b, c, ny * nz, nx * ny * nz],
        p.linear,
    )
}
