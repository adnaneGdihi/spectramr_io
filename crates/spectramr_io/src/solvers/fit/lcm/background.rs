//! What is left of a signal after the metabolites, modelled as a few damped exponentials: the
//! "Subtract" step of `quest`. The Hankel Grams and their eigenvectors come from the
//! backend, the poles from [`hsvd`], on the host.

use super::Mixtures;
use crate::core::error::{Error, Result};
use crate::core::scoped_par::{map_runs, threads_for, try_for_each_owned};
use crate::kernels::linalg::C64;
use crate::solvers::lowrank::HostMat;
use crate::solvers::lowrank::dense::Hankel;
use crate::solvers::lowrank::{hankel_host, hsvd};
use crate::solvers::space::C32;
use crate::solvers::space_cpu::CpuSpace;

/// The first `points` samples are modelled by `rank` exponentials.
#[derive(Clone, Copy)]
pub(in super::super) struct Model {
    pub(in super::super) points: usize,
    pub(in super::super) rank: usize,
}

impl Model {
    fn window(&self) -> usize {
        self.points / 2
    }
}

/// `left` `(items, n, h_w)` becomes its model, extended over all `n` samples; a component that does
/// not decay is dropped. A voxel without a fit, or without a model, is NaN.
pub(in super::super) fn model<S: Mixtures>(
    s: &S,
    m: &Model,
    (n, h_w): (usize, usize),
    left: &mut S::Vector,
) -> Result<()> {
    let (count, l) = (s.items() * h_w, m.window());
    let work = s.work(count, l)?;
    let (mut grams, mut vectors) = (s.mat(count, l, l)?, s.mat(count, l, l)?);
    let mut values = s.reals(count, l)?;
    s.hankel_grams(left, (n, h_w), m.points, &mut grams)?;
    s.eigh(&work, &grams, &mut values, &mut vectors, None)?;
    let (Some(signals), Some(v)) = (s.fetch_vector(left)?, s.fetch(&vectors)?) else {
        return Ok(());
    };
    let voxels: Vec<usize> = (0..count).collect();
    let series = |voxel: usize| {
        let (item, px) = (voxel / h_w, voxel % h_w);
        let at = move |i: usize| (item * n + i) * h_w + px;
        let first: Vec<C64> = (0..m.points)
            .map(|i| signals[at(i)])
            .map(|z| C64::new(z.re.into(), z.im.into()))
            .collect();
        if first.iter().any(|z| !z.is_finite()) {
            return None;
        }
        let leading: Vec<C64> = (v[voxel * l * l..][..l * l].chunks(l))
            .flat_map(|row| row[l - m.rank..].iter().copied())
            .collect();
        let parts = hsvd::fit(&leading, m.rank, &first);
        if parts.is_empty() {
            return None;
        }
        let mut out = vec![C64::default(); n];
        for part in parts {
            if part.z.norm() < 1.0 {
                let mut value = part.c;
                for o in &mut out {
                    *o += value;
                    value *= part.z;
                }
            }
        }
        Some(out)
    };
    let modelled = map_runs(&voxels, s.host_threads(), |run| {
        run.iter().map(|&voxel| series(voxel)).collect::<Vec<_>>()
    });
    let mut all = vec![C32::new(f32::NAN, f32::NAN); signals.len()];
    for (voxel, values) in modelled.into_iter().flatten().enumerate() {
        let (item, px) = (voxel / h_w, voxel % h_w);
        for (i, z) in values.iter().flatten().enumerate() {
            all[(item * n + i) * h_w + px] = C32::new(z.re as f32, z.im as f32);
        }
    }
    s.store(&all, left)
}

/// [`Mixtures::hankel_grams`] on the host. The Gram of a series that is not finite is 0.
pub(in super::super) fn host_grams(
    s: &CpuSpace,
    y: &[C32],
    (n, h_w): (usize, usize),
    points: usize,
    grams: &mut HostMat,
) -> Result<()> {
    let l = grams.cols;
    let g = Hankel {
        coils: 1,
        h: 1,
        w: points,
        kernel: (1, l),
    };
    let tasks: Vec<_> = grams.data.chunks_mut(l * l).enumerate().collect();
    let threads = threads_for(16 * tasks.len() * l * points, s.threads());
    try_for_each_owned(tasks, threads, |(voxel, out)| {
        let (item, px) = (voxel / h_w, voxel % h_w);
        let series: Vec<C32> = (0..points).map(|i| y[(item * n + i) * h_w + px]).collect();
        if series.iter().any(|z| !z.is_finite()) {
            out.fill(C64::default());
            return Ok::<_, Error>(());
        }
        hankel_host::gram(&g, &series, out, 1)
    })
}
