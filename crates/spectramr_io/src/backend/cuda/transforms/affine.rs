//! `Affine` (`RandomAffine` with its recorded twin options) on the device. Per item the host
//! builds the image grid (`grid_of` on the item's `affine` option, identity when absent) and the
//! output-to-input map (`affine_map`); `af_lines` evaluates `interp/run.rs`'s scanline ends on
//! the device and `af_sample` samples every voxel (nearest, linear, or cubic B-spline over the
//! prefiltered channels of `bs_line`) in the host's float64 order, so the output is bitwise the
//! host stage's. The default is the item's number, each channel's minimum (a NaN winning,
//! reduced on the device), its border mean (`pad.rs`) or its Otsu border default (`otsu.rs`, which
//! reports the borders the host refuses in the item's status).

use super::common::{aligned, build_opts, u};
use super::elastic::split_affine;
use super::{Call, Dev};
use crate::backend::cuda::runtime::rt::Arg;
use crate::core::error::{Error, Result};
use crate::kernels::interp::{Interp, interp_of};
use crate::sample::itk_grid::grid_of;
use crate::transforms::stage::warp::{Affine, PadValue};
use crate::transforms::warp::affine_map;

const AG: usize = 34;
const EP: usize = 64;

/// Where an item's per-channel default comes from.
#[derive(Clone, Copy, PartialEq, Debug)]
enum Kind {
    Number,
    Minimum,
    Mean,
    Otsu,
}

/// Per item the geometry row, the sampling mode (0 nearest, 1 linear, 2 B-spline), the default's
/// kind and the numbers of a `Number` default.
fn plan(call: &Call) -> Result<(Vec<f64>, u32, Kind, Vec<f32>)> {
    let size = [call.shape[2], call.shape[3], call.shape[4]];
    let (mut g, mut lin, mut kinds, mut num) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    for k in 0..call.shape[0] {
        let (opts, a) = split_affine(&call.items[k])?;
        let st = build_opts::<Affine>(opts)?;
        lin.push(match interp_of(&st.image_interp)? {
            Interp::Nearest => 0u32,
            Interp::Linear => 1,
            Interp::BSpline => 2,
        });
        kinds.push(match st.pad_value {
            PadValue::Number(v) => {
                num.extend(std::iter::repeat_n(v as f32, call.shape[1]));
                Kind::Number
            }
            PadValue::Minimum => Kind::Minimum,
            PadValue::Borders { otsu: false } => Kind::Mean,
            PadValue::Borders { otsu: true } => Kind::Otsu,
        });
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
    let kind = super::common::same(&kinds, "the kind of default pad value")?;
    Ok((g, linear, kind, num))
}

pub(super) fn table_bytes(call: &Call) -> Result<usize> {
    let [b, c, _, ny, nz] = call.shape;
    let (_, mode, kind, _) = plan(call)?;
    let mean = match kind {
        Kind::Mean => super::pad::table_bytes(call.shape),
        Kind::Otsu => super::otsu::table_bytes(call.shape),
        _ => 0,
    };
    let coef = if mode == 2 {
        aligned(8 * call.shape.iter().product::<usize>())
    } else {
        0
    };
    Ok(aligned(8 * AG * b)
        + aligned(48 * b * ny * nz)
        + aligned(4 * b * c * EP)
        + aligned(4 * b * c)
        + coef
        + mean)
}

pub(super) fn affine(dev: &Dev, call: &Call, (x, out): (u64, u64)) -> Result<()> {
    let (g, mode, kind, num) = plan(call)?;
    let [b, c, nx, ny, nz] = call.shape;
    let mut sc = super::intensity::scratch(dev);
    let tg = super::intensity::up(dev, &mut sc, &g)?;
    let lines = sc.take(48 * b * ny * nz)?;
    let part = sc.take(4 * b * c * EP)?;
    if kind != Kind::Otsu && dev.status != 0 {
        dev.l.zero(dev.status, 4 * b)?; // only the Otsu default refuses data
    }
    let fill = match kind {
        Kind::Number => super::intensity::up(dev, &mut sc, &num)?,
        Kind::Mean => {
            let fill = sc.take(4 * b * c)?;
            super::pad::border_mean(dev, &mut sc, x, call.shape, fill)?;
            fill
        }
        Kind::Otsu => {
            let fill = sc.take(4 * b * c)?;
            super::otsu::border_otsu(dev, &mut sc, x, call.shape, fill)?;
            fill
        }
        Kind::Minimum => {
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
        super::resample::bs_prefilter((&dev.c, "bs_lift"), x, coef, call.shape)?;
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
    let kernel = if mode == 2 {
        "af_sample_bs"
    } else {
        "af_sample"
    };
    dev.c.run(kernel, (blocks, b as u32), 256, &mut a)
}
