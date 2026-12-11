//! `ElasticDeformation` / `RandomElasticDeformation` on the device: per item the host builds the
//! image and control-grid maps (`grid_of`, `control_grid`) and the coefficients
//! (`elastic_coefficients`; the random stage's points from its stream, as the host draws them),
//! and `tf_elastic` maps every voxel through `Field::map`'s separable sum and samples it in the
//! host's float64 order, so the output is bitwise the host stage's. The default value is each
//! channel's minimum (`PadValue::Minimum`, a NaN winning), reduced on the device.

use super::super::super::core::error::{Error, Result};
use super::super::super::core::geometry::Affine;
use super::super::super::core::meta::Meta;
use super::super::super::kernels::cuda::rt::Arg;
use super::super::super::kernels::interp::bspline_field::control_grid;
use super::super::super::kernels::interp::grid::Maps;
use super::super::super::kernels::interp::{Interp, interp_of};
use super::super::super::rng::Stream;
use super::super::super::sample::itk_grid::grid_of;
use super::super::stage::warp::{Elastic, RandomElastic, coarse_points};
use super::super::warp::elastic_coefficients;
use super::common::{aligned, build_opts, same, u};
use super::{Call, Dev};

/// Doubles per item in the geometry table (`EG` of `stage.cu`).
const EG: usize = 40;
/// Minimum partials per channel (`EP` of `stage.cu`).
const EP: usize = 64;
const IDENTITY: Affine = [
    [1.0, 0.0, 0.0, 0.0],
    [0.0, 1.0, 0.0, 0.0],
    [0.0, 0.0, 1.0, 0.0],
    [0.0, 0.0, 0.0, 1.0],
];

/// An item's `affine` option (4 x 4, the image's), removed from the stage options; identity when
/// absent.
fn split_affine(opts: &[(String, Meta)]) -> Result<(Vec<(String, Meta)>, Affine)> {
    let (aff, rest): (Vec<_>, Vec<_>) = opts.iter().cloned().partition(|(n, _)| n == "affine");
    let Some((_, m)) = aff.into_iter().next() else {
        return Ok((rest, IDENTITY));
    };
    let flat: Vec<f64> = match &m {
        Meta::Floats { values, .. } => values.clone(),
        Meta::Tuple(rows) | Meta::List(rows) => rows
            .iter()
            .flat_map(|r| match r {
                Meta::Tuple(v) | Meta::List(v) => v.clone(),
                other => vec![other.clone()],
            })
            .map(|v| match v {
                Meta::Float(f) => Ok(f),
                Meta::Int(i) => Ok(i as f64),
                _ => Err(Error::Value("affine entries must be numbers".into())),
            })
            .collect::<Result<_>>()?,
        _ => return Err(Error::Value("affine must be a 4 x 4 array".into())),
    };
    if flat.len() != 16 {
        return Err(Error::Value(format!(
            "affine has {} entries, not 16",
            flat.len()
        )));
    }
    let mut a = IDENTITY;
    for (r, row) in a.iter_mut().enumerate() {
        row.copy_from_slice(&flat[4 * r..4 * r + 4]);
    }
    Ok((rest, a))
}

/// One item's twin (fixed points) as the stage it names builds it.
fn twin(call: &Call, k: usize, opts: Vec<(String, Meta)>) -> Result<Elastic> {
    if call.name == "ElasticDeformation" {
        return build_opts::<Elastic>(opts);
    }
    let r = build_opts::<RandomElastic>(opts)?;
    let seed = call.seeds.and_then(|s| s.get(k)).ok_or_else(|| {
        Error::Value("RandomElasticDeformation on the device needs each item's stream key".into())
    })?;
    let c = r.control;
    let u = coarse_points(
        &Stream::from_owner_seed(*seed),
        c,
        r.twin.max_displacement,
        r.locked,
    )?;
    Ok(Elastic {
        shape: [c[0], c[1], c[2], 3],
        points: u.iter().map(|&v| v as f64).collect(),
        ..r.twin
    })
}

fn push_maps(g: &mut Vec<f64>, m: &Maps, point: bool) {
    g.extend(m.origin);
    if point {
        g.extend(m.to_point.iter().flatten());
    }
    g.extend(m.to_index.iter().flatten());
}

/// The geometry table, the coefficients and whether the items sample linearly.
pub(super) fn plan(call: &Call) -> Result<(Vec<f64>, Vec<f64>, bool)> {
    let size = [call.shape[2], call.shape[3], call.shape[4]];
    let (mut geo, mut coef, mut lin) = (Vec::new(), Vec::new(), Vec::new());
    for k in 0..call.shape[0] {
        let (opts, affine) = split_affine(&call.items[k])?;
        let e = twin(call, k, opts)?;
        lin.push(match interp_of(&e.image_interp)? {
            Interp::Linear => true,
            Interp::Nearest => false,
            Interp::BSpline => {
                return Err(Error::Unsupported(
                    "ElasticDeformation with B-spline image interpolation has no CUDA stage yet"
                        .into(),
                ));
            }
        });
        let at = geo.len();
        geo.resize(at + EG, 0.0);
        if e.max_displacement.iter().all(|&v| v == 0.0) {
            geo[at + 37] = 1.0;
            continue;
        }
        let cs = e.shape;
        if cs[3] != 3
            || cs[..3].iter().any(|&n| n < 4)
            || e.points.len() != cs.iter().product::<usize>()
        {
            return Err(Error::Value(format!(
                "control points {cs:?} must be (nx, ny, nz, 3) with at least 4 per axis"
            )));
        }
        let grid = grid_of(&affine, size);
        let ctl = control_grid(&grid, [cs[0] - 3, cs[1] - 3, cs[2] - 3])?;
        let mut g = Vec::with_capacity(EG);
        push_maps(&mut g, &grid.maps()?, true);
        push_maps(&mut g, &ctl.maps()?, false);
        g.extend(ctl.size.map(|n| n as f64));
        g.push(coef.len() as f64);
        geo[at..at + g.len()].copy_from_slice(&g);
        coef.extend(elastic_coefficients(&e.points, e.invert, size[2])?);
    }
    Ok((geo, coef, same(&lin, "the image interpolation")?))
}

fn offsets(call: &Call, geo: usize, coef: usize) -> [usize; 4] {
    let bc = call.shape[0] * call.shape[1];
    let c0 = aligned(8 * geo);
    let p0 = c0 + aligned(8 * coef.max(1));
    let f0 = p0 + aligned(4 * bc * EP);
    [c0, p0, f0, f0 + 4 * bc]
}

/// Table bytes: geometry, coefficients, the minimum partials and the defaults.
pub(super) fn table_bytes(call: &Call) -> Result<usize> {
    let (geo, coef, _) = plan(call)?;
    Ok(offsets(call, geo.len(), coef.len())[3])
}

pub(super) fn elastic(dev: &Dev, call: &Call, (x, out): (u64, u64)) -> Result<()> {
    let (geo, coef, linear) = plan(call)?;
    let [c0, p0, f0, _] = offsets(call, geo.len(), coef.len());
    let tg = dev.table(0, &geo)?;
    let tc = if coef.is_empty() {
        dev.at(dev.lay.tab + c0)
    } else {
        dev.table(c0, &coef)?
    };
    let (part, fill) = (dev.at(dev.lay.tab + p0), dev.at(dev.lay.tab + f0));
    let [b, c, nx, ny, nz] = call.shape;
    let vol = nx * ny * nz;
    let rows = u32::try_from(b * c).map_err(|_| Error::Unsupported("too many channels".into()))?;
    dev.l.run(
        "tf_min_part",
        (EP as u32, rows),
        256,
        &mut [Arg::P(x), Arg::P(part), Arg::L(vol as u64)],
    )?;
    dev.l.run(
        "tf_min_fold",
        (rows, 1),
        256,
        &mut [Arg::P(part), Arg::P(fill)],
    )?;
    let blocks = u32::try_from(vol.div_ceil(256))
        .map_err(|_| Error::Unsupported(format!("{vol} voxels exceed one launch")))?;
    let mut a = [
        Arg::P(x),
        Arg::P(out),
        Arg::P(tg),
        Arg::P(tc),
        Arg::P(fill),
        u(c),
        u(nx),
        u(ny),
        u(nz),
        u(usize::from(linear)),
    ];
    dev.l.run("tf_elastic", (blocks, b as u32), 256, &mut a)
}
