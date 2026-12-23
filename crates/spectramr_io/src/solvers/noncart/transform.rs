//! The NUFFT a non-Cartesian operator runs on: what a backend adds to [`Space`] and its host half.
//! Data off the grid is `(items, frames, coils, M)`, coil images `(items, frames, coils, h, w)`.
//! A *block* is what one trajectory and one set of weights serve: everything when both are shared,
//! else one `(item, frame)`.

use super::super::space::{C32, Lead, Space};
use super::super::space_cpu::{CpuSpace, CpuVector, CpuWeights};
use super::pairs::{CpuSegments, Keys, Segmented};
use crate::core::error::Result;
use crate::core::scoped_par::try_for_each_run;
use crate::kernels::nufft::toeplitz_tiles::Tiled;
use crate::kernels::nufft::{Geometry, Plan, Toeplitz, adjoint_into, forward_into, pipe_dcf_into};

/// What fixes a [`Ops::Transform`].
pub struct Spec<'a, S: Space + ?Sized> {
    pub geo: Geometry,
    /// `(lead, 2, M)` radians per voxel, row 0 on the image's first axis.
    pub traj: &'a S::Weights,
    pub traj_lead: Lead,
    /// `(lead, M)`, the square root of the weight of the squared error of each sample.
    pub root: (&'a S::Weights, Lead),
    pub items: usize,
    pub frames: usize,
    pub coils: usize,
    pub m: usize,
    /// Whether to build the Toeplitz kernels of the normal operator.
    pub kernels: bool,
}

impl<S: Space + ?Sized> Spec<'_, S> {
    fn shared(&self) -> bool {
        self.traj_lead == Lead::ONE && self.root.1 == Lead::ONE
    }

    /// The blocks and the coil planes of each.
    pub fn blocks(&self) -> (usize, usize) {
        let all = self.items * self.frames;
        if self.shared() {
            (1, all * self.coils)
        } else {
            (all, self.coils)
        }
    }

    /// The distinct trajectory and weights of the blocks, each with one Toeplitz kernel, and the
    /// place of every block's in them.
    pub fn distinct(&self) -> (Vec<(usize, usize)>, Vec<usize>) {
        distinct(self.blocks().0, |b| self.at(b))
    }

    /// The trajectory and the weights of block `b`.
    pub fn at(&self, b: usize) -> (usize, usize) {
        let (i, f) = (b / self.frames, b % self.frames);
        (self.traj_lead.at(i, f), self.root.1.at(i, f))
    }
}

/// The distinct values of `at(0..n)` in order of appearance, and the place of each in them.
pub(super) fn distinct<T: PartialEq>(n: usize, at: impl Fn(usize) -> T) -> (Vec<T>, Vec<usize>) {
    let mut found = Vec::new();
    let place = |i| {
        let v = at(i);
        found.iter().position(|w| *w == v).unwrap_or_else(|| {
            found.push(v);
            found.len() - 1
        })
    };
    let of = (0..n).map(place).collect();
    (found, of)
}

pub trait Ops: super::super::fit::Ops {
    /// The plans (and kernels) of one call.
    type Transform;
    /// The Toeplitz kernels of a segmented off-resonance operator.
    type Segments;

    fn transform(&self, spec: &Spec<Self>) -> Result<Self::Transform>;
    /// `y = N x` over the coil images, or `y = N^H x` over the samples when `adjoint`.
    fn nufft(
        &self,
        t: &mut Self::Transform,
        adjoint: bool,
        x: &Self::Vector,
        y: &mut Self::Vector,
    ) -> Result<()>;
    /// `out = N^H W N x` over the coil images, by the Toeplitz kernels.
    fn toeplitz(
        &self,
        t: &mut Self::Transform,
        x: &Self::Vector,
        out: &mut Self::Vector,
    ) -> Result<()>;
    /// The kernels and the phases of [`Ops::segmented`], for `keys` of `by`'s field maps.
    fn segments(&self, spec: &Spec<Self>, by: &Segmented, keys: Keys) -> Result<Self::Segments>;
    /// `out = sum_{l m} conj(p_l) N^H (W conj(b_l) b_m) N (p_m x)` over the coil images: the normal
    /// operator of `sum_m b_m N p_m`, by a Toeplitz kernel for each pair.
    fn segmented(
        &self,
        t: &mut Self::Segments,
        x: &Self::Vector,
        out: &mut Self::Vector,
    ) -> Result<()>;
    /// The square root of the Pipe-Menon density weights of each trajectory, `(T, M)`.
    fn density(&self, spec: &Spec<Self>, iterations: usize) -> Result<Self::Weights>;
    /// `x = values`, in a method's setup only.
    fn load(&self, values: &[C32], x: &mut Self::Vector) -> Result<()>;
}

pub struct CpuTransform {
    plans: Vec<Plan>,
    khat: Vec<Tiled>,
    /// The kernel of each block.
    kernel: Vec<usize>,
    /// The trajectory of each block.
    of: Vec<usize>,
    image: (usize, usize),
    planes: usize,
    m: usize,
}

/// `f(first plane, planes of x, planes of y, threads)` over the `(blocks, planes)`, `from` elements
/// to `to` and never two blocks at once: the threads share the planes, or work inside one block
/// after the other where they are more.
pub(super) fn over(
    (blocks, p): (usize, usize),
    threads: usize,
    (x, from): (&[C32], usize),
    (y, to): (&mut [C32], usize),
    f: impl Fn(usize, &[C32], &mut [C32], usize) -> Result<()> + Sync,
) -> Result<()> {
    if blocks * p < threads || to == 0 {
        return (0..blocks).try_for_each(|b| {
            let (x, y) = (
                &x[b * p * from..][..p * from],
                &mut y[b * p * to..][..p * to],
            );
            f(b * p, x, y, threads)
        });
    }
    try_for_each_run(y, to, threads, |first, run| {
        let (mut at, mut rest) = (first, run);
        while !rest.is_empty() {
            let n = (p - at % p).min(rest.len() / to);
            let (now, later) = rest.split_at_mut(n * to);
            f(at, &x[at * from..][..n * from], now, 1)?;
            (at, rest) = (at + n, later);
        }
        Ok(())
    })
}

/// `traj` `(T, 2, M)` as its rows.
pub(super) fn rows<'a>(traj: &'a CpuWeights, t: usize, m: usize) -> (&'a [f32], &'a [f32]) {
    traj.get()[2 * m * t..2 * m * (t + 1)].split_at(m)
}

impl<'a> Ops for CpuSpace<'a> {
    type Transform = CpuTransform;
    type Segments = CpuSegments;

    fn transform(&self, spec: &Spec<Self>) -> Result<CpuTransform> {
        let (threads, m) = (self.threads(), spec.m);
        let count = spec.traj_lead.items * spec.traj_lead.frames;
        let plans = (0..count)
            .map(|t| {
                let (k0, k1) = rows(spec.traj, t, m);
                Plan::new(spec.geo, k0, k1, threads)
            })
            .collect::<Result<Vec<_>>>()?;
        let (blocks, planes) = spec.blocks();
        let of: Vec<usize> = (0..blocks).map(|b| spec.at(b).0).collect();
        let (pairs, kernel) = spec.distinct();
        let mut khat = Vec::new();
        for (t, w) in pairs.into_iter().filter(|_| spec.kernels) {
            let weights: Vec<f32> = (spec.root.0.get()[m * w..m * (w + 1)].iter())
                .map(|v| v * v)
                .collect();
            let (k0, k1) = rows(spec.traj, t, m);
            let k = Toeplitz::new(spec.geo, k0, k1, Some(&weights), threads)?;
            khat.push(Tiled::new(spec.geo.image, 1, |_| k.khat(), threads));
        }
        Ok(CpuTransform {
            plans,
            khat,
            kernel,
            of,
            image: spec.geo.image,
            planes,
            m,
        })
    }

    fn nufft(
        &self,
        t: &mut CpuTransform,
        adjoint: bool,
        x: &CpuVector<'a>,
        y: &mut CpuVector<'a>,
    ) -> Result<()> {
        let (hw, m) = (t.image.0 * t.image.1, t.m);
        let (from, to) = if adjoint { (m, hw) } else { (hw, m) };
        over(
            (t.of.len(), t.planes),
            self.threads(),
            (x.get(), from),
            (y.get_mut()?, to),
            |at, x, y, n| {
                let plan = &t.plans[t.of[at / t.planes]];
                if adjoint {
                    adjoint_into(plan, x, None, y, n)
                } else {
                    forward_into(plan, x, y, n)
                }
            },
        )
    }

    fn toeplitz(
        &self,
        t: &mut CpuTransform,
        x: &CpuVector<'a>,
        out: &mut CpuVector<'a>,
    ) -> Result<()> {
        let hw = t.image.0 * t.image.1;
        over(
            (t.of.len(), t.planes),
            self.threads(),
            (x.get(), hw),
            (out.get_mut()?, hw),
            |at, x, y, n| t.khat[t.kernel[at / t.planes]].apply(|_| None, x, y, n),
        )
    }

    fn segments(&self, spec: &Spec<Self>, by: &Segmented, keys: Keys) -> Result<CpuSegments> {
        self.pair_kernels(spec, by, keys)
    }

    fn segmented(
        &self,
        t: &mut CpuSegments,
        x: &CpuVector<'a>,
        out: &mut CpuVector<'a>,
    ) -> Result<()> {
        self.by_pairs(t, x, out)
    }

    fn density(&self, spec: &Spec<Self>, iterations: usize) -> Result<CpuWeights<'a>> {
        let m = spec.m;
        let count = spec.traj_lead.items * spec.traj_lead.frames;
        let mut out = vec![0.0; count * m];
        for (t, row) in out.chunks_mut(m).enumerate() {
            let (k0, k1) = rows(spec.traj, t, m);
            let plan = Plan::new(spec.geo, k0, k1, self.threads())?;
            pipe_dcf_into(&plan, k0, k1, iterations, row)?;
            row.iter_mut().for_each(|v| *v = v.sqrt());
        }
        Ok(CpuWeights::Own(out))
    }

    fn load(&self, values: &[C32], x: &mut CpuVector<'a>) -> Result<()> {
        x.get_mut()?.copy_from_slice(values);
        Ok(())
    }
}
