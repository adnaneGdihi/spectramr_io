//! `hsvd`: the state-space fit of a sum of damped exponentials. The leading right singular vectors
//! of the Hankel matrix span the conjugate Vandermonde vectors of the poles; their shift
//! invariance gives the poles, a linear fit the amplitudes. HLSVD drops a frequency band.

use super::Ops;
use super::dense::Hankel;
use super::ritz::Ritz;
use super::sake::EIGEN;
use crate::core::error::{Error, Result};
use crate::kernels::linalg::{C64, eig};
use crate::sample::args::Ty;
use crate::solvers::algo::{Algorithm, Takes};
use crate::solvers::check::Shape;
use crate::solvers::meta::*;
use crate::solvers::methods::{Inputs, Record, Stat};
use crate::solvers::params::{Default, Must, ParamSpec, Params};
use crate::solvers::space::{C32, per};

const STATE_SPACE: Algorithm = Algorithm {
    name: "state_space",
    takes: Takes::Nothing,
};

/// The accepted projector error of the subspace path: far below `sake`'s, the poles are read off
/// the vectors themselves.
const TOLERANCE: f64 = 1e-6;

/// The largest model order: its poles come from a dense eigen-solve.
const MAX_ORDER: usize = 64;

const PARAMS: &[ParamSpec] = &[
    ParamSpec {
        name: "rank",
        ty: Ty::Int,
        default: Default::Required,
        must: Must::AtLeast(1.0),
        doc: "Number of damped exponentials K.",
    },
    ParamSpec {
        name: "dt",
        ty: Ty::Number,
        default: Default::Required,
        must: Must::Above(0.0),
        doc: "Dwell time in seconds.",
    },
    ParamSpec {
        name: "window",
        ty: Ty::Maybe(&Ty::Int),
        default: Default::None,
        must: Must::AtLeast(2.0),
        doc: "Columns of the Hankel matrix; None takes half the signal.",
    },
    ParamSpec {
        name: "remove_low",
        ty: Ty::Maybe(&Ty::Number),
        default: Default::None,
        must: Must::Any,
        doc: "With remove_high: the components with a frequency in [remove_low, remove_high] Hz \
              are subtracted from signal (HLSVD water removal).",
    },
    ParamSpec {
        name: "remove_high",
        ty: Ty::Maybe(&Ty::Number),
        default: Default::None,
        must: Must::Any,
        doc: "The other edge of the band.",
    },
];

const fn per_component(name: &'static str, unit: &'static str) -> OutputSpec {
    OutputSpec {
        name,
        real: true,
        unit,
        dims: &[Dim::Count("rank")],
    }
}

pub static META: SolverMeta = SolverMeta {
    name: "hsvd",
    doc: "Fits K damped exponentials a exp(i phi) exp((2 pi i f - pi dnu) n dt) to free induction \
          decays (..., 1, 1, samples), sorted by frequency. A linewidth dnu <= 0 is a growing \
          component, returned as found.",
    citation: "Barkhuijsen et al., J Magn Reson 73:553 (1987); Pijnappel et al., J Magn Reson \
               97:122 (1992)",
    family: Family::Direct,
    algorithm: STATE_SPACE,
    operator: "identity",
    regularisers: &[],
    tier: 2,
    input_domain: Domain::Kspace,
    solve_domain: Domain::Lifted,
    output_domain: Domain::Kspace,
    trajectory: Trajectory::Cartesian,
    sampling: Sampling::Any,
    accel_limit: "none: every sample is measured",
    workflows: &[Workflow::Spectroscopic],
    task: Task::ParameterMapping,
    signal_model: Some("mrs_lorentzian"),
    voxelwise: false,
    coupled: &[],
    map_sets: Axis::One,
    required: &[],
    optional: &[],
    arrays: &[],
    outputs: &[
        OutputSpec {
            name: "signal",
            real: false,
            unit: "as_input",
            dims: &[Dim::Coils, Dim::Plane],
        },
        per_component("frequencies_hz", "Hz"),
        per_component("linewidths_hz", "Hz"),
        per_component("amplitudes", "as_input"),
        per_component("phases_rad", "rad"),
    ],
    quality: &[],
    linear: false,
    convergence: Convergence::Direct,
    exact_prox: false,
    draws: false,
    params: &[PARAMS, EIGEN],
    refuse,
};

fn hankel((coils, h, w): (usize, usize, usize), p: &Params) -> Result<(Hankel, usize)> {
    let rank = p.count("rank")?;
    let window = p.integer("window")?.map_or(w / 2, |v| v as usize);
    if coils != 1 || h != 1 || rank > MAX_ORDER || w < 4 * rank {
        return Err(Error::Value(format!(
            "hsvd: signals are (..., 1, 1, samples) with rank <= {MAX_ORDER} and samples >= \
             4 rank, got {coils} coils, a {h} x {w} plane and rank {rank}"
        )));
    }
    if window <= rank || window + rank > w {
        return Err(Error::Value(format!(
            "hsvd: the window must be in {}..={}, got {window}",
            rank + 1,
            w - rank
        )));
    }
    if p.maybe("remove_low")?.is_some() != p.maybe("remove_high")?.is_some() {
        return Err(Error::Value(
            "hsvd: give remove_low and remove_high together".into(),
        ));
    }
    let hankel = Hankel {
        coils,
        h,
        w,
        kernel: (1, window),
    };
    Ok((hankel, rank))
}

fn refuse(s: &Shape, p: &Params) -> Result<()> {
    let grid = s.coils.grid;
    hankel((s.coils.coils, grid.h, grid.w), p).map(|_| ())
}

/// `x` of `a x = b`, `a` `(k, k)` and `b` `(k, m)` row-major, by elimination with row pivoting; a
/// singular `a` leaves non-finite values.
fn solve(mut a: Vec<C64>, mut b: Vec<C64>, k: usize) -> Vec<C64> {
    let m = b.len() / k;
    for j in 0..k {
        let pivot = (j..k)
            .max_by(|&x, &y| a[x * k + j].norm().total_cmp(&a[y * k + j].norm()))
            .unwrap_or(j);
        (0..k).for_each(|c| a.swap(j * k + c, pivot * k + c));
        (0..m).for_each(|c| b.swap(j * m + c, pivot * m + c));
        for r in j + 1..k {
            let f = a[r * k + j] / a[j * k + j];
            (j..k).for_each(|c| a[r * k + c] = a[r * k + c] - f * a[j * k + c]);
            (0..m).for_each(|c| b[r * m + c] = b[r * m + c] - f * b[j * m + c]);
        }
    }
    for j in (0..k).rev() {
        for c in 0..m {
            let s: C64 = (j + 1..k).map(|r| a[j * k + r] * b[r * m + c]).sum();
            b[j * m + c] = (b[j * m + c] - s) / a[j * k + j];
        }
    }
    b
}

/// One fitted component: pole and complex amplitude.
struct Component {
    z: C64,
    c: C64,
}

/// The components of `signal` from `v`, the `(window, k)` leading right singular vectors.
fn fit(v: &[C64], k: usize, signal: &[C64]) -> Result<Vec<Component>> {
    let l = v.len() / k;
    let w: Vec<C64> = v.iter().map(|z| z.conj()).collect();
    let (mut top, mut shifted) = (vec![C64::default(); k * k], vec![C64::default(); k * k]);
    for r in 0..l - 1 {
        for a in 0..k {
            for b in 0..k {
                top[a * k + b] += w[r * k + a].conj() * w[r * k + b];
                shifted[a * k + b] += w[r * k + a].conj() * w[(r + 1) * k + b];
            }
        }
    }
    let z = solve(top, shifted, k);
    let (mut poles, mut vectors) = (vec![C64::default(); k], vec![C64::default(); k * k]);
    eig(&z, k, &mut poles, &mut vectors)?;
    let (mut gram, mut rhs) = (vec![C64::default(); k * k], vec![C64::default(); k]);
    let mut power = vec![C64::new(1.0, 0.0); k];
    for s in signal {
        for a in 0..k {
            rhs[a] += power[a].conj() * s;
            for b in 0..k {
                gram[a * k + b] += power[a].conj() * power[b];
            }
        }
        power.iter_mut().zip(&poles).for_each(|(p, z)| *p *= z);
    }
    let amplitudes = solve(gram, rhs, k);
    let mut out: Vec<Component> = (poles.into_iter().zip(amplitudes))
        .map(|(z, c)| Component { z, c })
        .collect();
    out.sort_by(|a, b| a.z.arg().total_cmp(&b.z.arg()));
    Ok(out)
}

pub fn run<S: Ops>(
    s: &S,
    i: Inputs<S>,
    p: &Params,
    out: &mut [S::Vector],
    rec: &Record<S>,
) -> Result<()> {
    let grid = i.coils.grid;
    let (g, rank) = hankel((i.coils.coils, grid.h, grid.w), p)?;
    let (y, items, samples) = (i.y.kspace()?, s.items(), grid.w);
    let full = p.text("eigen")? == "full";
    let mut eig_ = Ritz::new(s, g.cols(), Some(rank), full)?;
    eig_.tolerance = TOLERANCE;
    let k = eig_.columns();
    let work = s.work(items, g.cols())?;
    let mut lifted = s.mat(1, g.rows(), g.cols())?;
    let mut gram = s.mat(items, g.cols(), g.cols())?;
    for item in 0..items {
        s.hankel_gram(&g, y, item, (&mut lifted, &work), &mut gram)?;
    }
    eig_.seed(s)?;
    eig_.run(s, &work, &gram, false)?;
    rec.put(s, Stat::FullSteps, per(&eig_.flags))?;
    rec.put(s, Stat::SubspaceSteps, per(&eig_.tried))?;
    let (Some(signals), Some(u)) = (s.fetch_vector(y)?, s.fetch(&eig_.u)?) else {
        return rec.done(s);
    };
    let dt = p.number("dt")?;
    let band = p.maybe("remove_low")?.zip(p.maybe("remove_high")?);
    let mut columns = vec![vec![C32::default(); items * rank]; 4];
    let mut kept = signals.clone();
    for item in 0..items {
        let signal: Vec<C64> = (signals[item * samples..][..samples].iter())
            .map(|z| C64::new(z.re.into(), z.im.into()))
            .collect();
        // The last `rank` of the `k` columns are the leading vectors.
        let v: Vec<C64> = (u[item * g.cols() * k..][..g.cols() * k].chunks(k))
            .flat_map(|row| row[k - rank..].iter().copied())
            .collect();
        let finite = v.iter().chain(&signal).all(|z| z.is_finite());
        let parts = if finite {
            fit(&v, rank, &signal)?
        } else {
            Vec::new()
        };
        let real = |v: f64| C32::new(v as f32, 0.0);
        for (j, part) in parts.iter().enumerate() {
            let at = item * rank + j;
            let f = part.z.arg() / (std::f64::consts::TAU * dt);
            columns[0][at] = real(f);
            columns[1][at] = real(-part.z.norm().ln() / (std::f64::consts::PI * dt));
            columns[2][at] = real(part.c.norm());
            columns[3][at] = real(part.c.arg());
            if band.is_some_and(|(a, b)| f >= a.min(b) && f <= a.max(b)) {
                let mut power = C64::new(1.0, 0.0);
                for o in &mut kept[item * samples..][..samples] {
                    let v = part.c * power;
                    *o -= C32::new(v.re as f32, v.im as f32);
                    power *= part.z;
                }
            }
        }
        if !finite {
            columns.iter_mut().for_each(|c| {
                c[item * rank..][..rank].fill(C32::new(f32::NAN, 0.0));
            });
        }
    }
    s.store(&kept, &mut out[0])?;
    for (values, o) in columns.iter().zip(&mut out[1..]) {
        s.store(values, o)?;
    }
    rec.done(s)
}
