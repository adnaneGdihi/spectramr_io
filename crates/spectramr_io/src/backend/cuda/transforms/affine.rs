//! `Affine` (`RandomAffine` with its recorded twin options) on the device. Per item the host
//! builds the image grid (`grid_of` on the item's `affine` option, identity when absent) and the
//! output-to-input map (`affine_map`); `af_lines` evaluates `interp/run.rs`'s scanline ends on
//! the device and `af_sample` samples every voxel (nearest, linear, or cubic B-spline over the
//! prefiltered channels of `bs_line`) in the host's float64 order, so the output is bitwise the
//! host stage's. The default is the item's number or each channel's minimum (a NaN winning,
//! reduced on the device); the border-mean defaults (`mean`/`otsu`) are refused by name.

use super::common::{aligned, build_opts, u};
use super::elastic::split_affine;
use super::{Call, Dev};
use crate::backend::cuda::runtime::rt::Arg;
use crate::core::error::{Error, Result};
use crate::kernels::interp::prefilter::pole;
use crate::kernels::interp::{Interp, interp_of};
use crate::sample::itk_grid::grid_of;
use crate::transforms::stage::warp::{Affine, PadValue};
use crate::transforms::warp::affine_map;

const AG: usize = 34;
const EP: usize = 64;

/// Per item the geometry row, the sampling mode (0 nearest, 1 linear, 2 B-spline) and the
/// defaults (`None`: each channel's minimum).
fn plan(call: &Call) -> Result<(Vec<f64>, u32, Option<Vec<f32>>)> {
    let size = [call.shape[2], call.shape[3], call.shape[4]];
    let (mut g, mut lin, mut num, mut minimum) = (Vec::new(), Vec::new(), Vec::new(), 0usize);
    for k in 0..call.shape[0] {
        let (opts, a) = split_affine(&call.items[k])?;
        let st = build_opts::<Affine>(opts)?;
        lin.push(match interp_of(&st.image_interp)? {
            Interp::Nearest => 0u32,
            Interp::Linear => 1,
            Interp::BSpline => 2,
        });
        match st.pad_value {
            PadValue::Number(v) => num.extend(std::iter::repeat_n(v as f32, call.shape[1])),
            PadValue::Minimum => minimum += 1,
            PadValue::Borders { .. } => {
                return Err(Error::Unsupported(
                    "Affine with a border-mean default (mean/otsu) has no CUDA stage yet".into(),
                ));
            }
        }
        let maps = grid_of(&a, size).maps()?;
        let pm = affine_map(&st.params, &a, size)?;
        g.extend(maps.origin);
        g.extend(maps.to_point.iter().flatten());
        g.extend(pm.m.iter().flatten());
        g.extend(pm.offset);
        g.extend(maps.to_index.iter().flatten());
        g.push(0.0);
    }
    let linear = super::common::same(&lin, "the image interpolation")?;
    match (minimum, num.is_empty()) {
        (0, _) => Ok((g, linear, Some(num))),
        (_, true) => Ok((g, linear, None)),
        _ => Err(Error::Value(
            "the items of one device call must share the kind of default pad value".into(),
        )),
    }
}

pub(super) fn table_bytes(call: &Call) -> Result<usize> {
    let [b, c, _, ny, nz] = call.shape;
    let coef = if plan(call)?.1 == 2 {
        aligned(8 * call.shape.iter().product::<usize>())
    } else {
        0
    };
    Ok(aligned(8 * AG * b)
        + aligned(48 * b * ny * nz)
        + aligned(4 * b * c * EP)
        + aligned(4 * b * c)
        + coef)
}

/// The prefiltered float64 coefficients of every channel (`prefilter::coefficients`).
fn prefilter(dev: &Dev, x: u64, coef: u64, shape: [usize; 5]) -> Result<()> {
    let n: usize = shape.iter().product();
    dev.runc(
        "bs_lift",
        n,
        &mut [Arg::P(x), Arg::P(coef), Arg::L(n as u64)],
    )?;
    let z = pole();
    let horizon = (1e-10f64.ln() / z.abs().ln()).ceil() as usize;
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
        dev.runc("bs_line", lines, &mut a)?;
    }
    Ok(())
}

pub(super) fn affine(dev: &Dev, call: &Call, (x, out): (u64, u64)) -> Result<()> {
    let (g, mode, num) = plan(call)?;
    let [b, c, nx, ny, nz] = call.shape;
    let mut sc = super::intensity::scratch(dev);
    let tg = super::intensity::up(dev, &mut sc, &g)?;
    let lines = sc.take(48 * b * ny * nz)?;
    let part = sc.take(4 * b * c * EP)?;
    let fill = match num {
        Some(v) => super::intensity::up(dev, &mut sc, &v)?,
        None => {
            let fill = sc.take(4 * b * c)?;
            let vol = (nx * ny * nz) as u64;
            let rows = (b * c) as u32;
            let mut a = [Arg::P(x), Arg::P(part), Arg::L(vol)];
            dev.c.run("tf_min_part", (EP as u32, rows), 256, &mut a)?;
            dev.c.run(
                "tf_min_fold",
                (rows, 1),
                256,
                &mut [Arg::P(part), Arg::P(fill)],
            )?;
            fill
        }
    };
    let coef = if mode == 2 {
        let coef = sc.take(8 * dev.elems())?;
        prefilter(dev, x, coef, call.shape)?;
        coef
    } else {
        0
    };
    let mut a = [Arg::P(tg), u(nx), u(ny), u(nz), u(b), Arg::P(lines)];
    dev.runc("af_lines", b * ny * nz, &mut a)?;
    let vol = nx * ny * nz;
    let blocks = u32::try_from(vol.div_ceil(256))
        .map_err(|_| Error::Unsupported(format!("{vol} voxels exceed one launch")))?;
    let mut a = [
        Arg::P(x),
        Arg::P(out),
        Arg::P(tg),
        Arg::P(lines),
        Arg::P(fill),
        Arg::P(coef),
        u(c),
        u(nx),
        u(ny),
        u(nz),
        Arg::U(mode),
    ];
    dev.c.run("af_sample", (blocks, b as u32), 256, &mut a)
}
