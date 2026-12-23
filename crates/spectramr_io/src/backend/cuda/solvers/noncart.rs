//! The device half of `solvers/noncart`: the transform over the CUDA NUFFT, its Toeplitz operator
//! and its density compensation (their owners' kernels), with every buffer carved from the
//! workspace, and the lane's own sample kernels.

use super::{CudaSpace, DevVector, DevWeights, Module, same};
use crate::backend::cuda::nufft::{self, Arg, dcf, fft, ops, toeplitz};
#[cfg(test)]
use crate::backend::cuda::precision_tests::Class::RelPeak;
use crate::backend::cuda::runtime::plan::{self, Precision};
use crate::core::error::Result;
use crate::kernels::nufft::Geometry;
use crate::solvers::noncart::{Keys, Ops, Segmented, Spec};
use crate::solvers::space::C32;

mod pairs;
use pairs::CudaSegments;

static NONCART: Module = Module {
    name: "solvers_noncart.cu",
    source: concat!(
        include_str!("../runtime/fconst.cuh"),
        include_str!("../runtime/reduce.cuh"),
        include_str!("common.cuh"),
        include_str!("dft.cuh"),
        include_str!("noncart.cu")
    ),
    kernels: &[
        "nc_square",
        "nc_sqrt",
        "nc_pair",
        "nc_pad",
        "nc_mix",
        "nc_crop",
    ],
};

pub struct CudaTransform {
    geo: Geometry,
    m: usize,
    /// Coil planes of a block.
    planes: usize,
    /// The trajectory of each block.
    of: Vec<usize>,
    /// The plan of each trajectory.
    plans: Vec<u64>,
    layout: ops::Layout,
    /// The kernels, `(2h, 2w)` each; 0 without.
    khat: u64,
    /// The kernel of each block.
    kernel: Vec<usize>,
    /// `planes` grids `(2h, 2w)`.
    grid: u64,
}

impl CudaSpace {
    /// Room for the cuFFT work of `batch` `(h, w)` grids.
    fn fft_room(&self, (h, w): (usize, usize), batch: usize) -> Result<()> {
        let bytes = plan::work_bytes_at(self.ordinal, &[h, w], batch, Precision::C64)?;
        self.library_room(bytes)
    }

    /// The kernels `(of, count, 2h, 2w)` of the trajectories and weights `of`; `samples(k, i)` puts the
    /// factors of the weights of kernel `i` of `of[k]` on the device and returns the address, 0
    /// for ones.
    fn khats(
        &self,
        spec: &Spec<Self>,
        of: &[(usize, usize)],
        count: usize,
        samples: impl Fn(usize, usize) -> Result<u64>,
    ) -> Result<u64> {
        let (geo, m) = (spec.geo, spec.m);
        let (h, w) = geo.image;
        let khat = self.take(32 * of.len() * count * h * w)?;
        let at = self.take(toeplitz::Scratch::new(&geo, m)?.bytes)?;
        self.fft_room((4 * h, 4 * w), 1)?;
        self.fft_room((2 * h, 2 * w), 1)?;
        let w2 = self.weights_of(spec.root.0.len)?;
        let n = w2.len;
        let mut a = [Arg::P(spec.root.0.ptr), Arg::P(w2.ptr), Arg::L(n as u64)];
        self.run_in(&NONCART, "nc_square", (n, 1), &mut a)?;
        let Some(l) = &self.l else { return Ok(khat) };
        let mut planned = None;
        for (k, &(t, wt)) in of.iter().enumerate() {
            for i in 0..count {
                let job = toeplitz::KernelJob {
                    traj: spec.traj.ptr + (8 * m * t) as u64,
                    m,
                    samples: samples(k, i)?,
                    weights: w2.ptr + (4 * m * wt) as u64,
                    scratch: at,
                    work: self.library_work(),
                    khat: khat + (32 * (k * count + i) * h * w) as u64,
                };
                if planned != Some(t) {
                    toeplitz::plan_kernel(self.ordinal, l.stream(), &geo, &job)?;
                    planned = Some(t);
                }
                toeplitz::kernel_from_plan(self.ordinal, l.stream(), &geo, &job)?;
            }
        }
        Ok(khat)
    }
}

impl CudaTransform {
    fn planned(&self, block: usize) -> ops::Planned<'_> {
        ops::Planned {
            geo: &self.geo,
            m: self.m,
            plan: self.plans[self.of[block]],
            lay: self.layout,
        }
    }
}

impl Ops for CudaSpace {
    type Transform = CudaTransform;
    type Segments = CudaSegments;

    fn transform(&self, spec: &Spec<Self>) -> Result<CudaTransform> {
        let (geo, m) = (spec.geo, spec.m);
        let (blocks, planes) = spec.blocks();
        let count = spec.traj_lead.items * spec.traj_lead.frames;
        let layout = ops::Layout::new(&geo, m)?;
        let plans = (0..count)
            .map(|_| self.take(layout.bytes))
            .collect::<Result<Vec<_>>>()?;
        let grid = self.take(8 * planes * geo.grid_len())?;
        self.fft_room(geo.grid, planes)?;
        let (pairs, kernel) = spec.distinct();
        let mut khat = 0;
        if spec.kernels {
            khat = self.khats(spec, &pairs, 1, |_, _| Ok(0))?;
        }
        if let Some(l) = &self.l {
            let nl = nufft::launch(self.ordinal, l.stream())?;
            for (t, &plan) in plans.iter().enumerate() {
                let traj = spec.traj.ptr + (8 * m * t) as u64;
                ops::build_checked_plan(&nl, &geo, traj, m, plan)?;
            }
        }
        Ok(CudaTransform {
            geo,
            m,
            planes,
            of: (0..blocks).map(|b| spec.at(b).0).collect(),
            plans,
            layout,
            khat,
            kernel,
            grid,
        })
    }

    fn nufft(
        &self,
        t: &mut CudaTransform,
        adjoint: bool,
        x: &DevVector,
        y: &mut DevVector,
    ) -> Result<()> {
        let Some(l) = &self.l else {
            return Ok(());
        };
        let nl = nufft::launch(self.ordinal, l.stream())?;
        let (hw, m, p) = (t.geo.image_len(), t.m, t.planes);
        let (from, to) = if adjoint { (m, hw) } else { (hw, m) };
        for b in 0..t.of.len() {
            let src = x.ptr + (8 * b * p * from) as u64;
            let dst = y.ptr + (8 * b * p * to) as u64;
            let planned = t.planned(b);
            let k = t.geo.grid;
            if adjoint {
                planned.spread(&nl, src, 0, t.grid, p, true)?;
                fft::fft_grids(&nl, self.ordinal, t.grid, k, p, self.library_work(), true)?;
                planned.crop(&nl, t.grid, dst, p)?;
            } else {
                planned.pad(&nl, src, t.grid, p)?;
                fft::fft_grids(&nl, self.ordinal, t.grid, k, p, self.library_work(), false)?;
                planned.interp(&nl, t.grid, dst, p)?;
            }
        }
        Ok(())
    }

    fn toeplitz(&self, t: &mut CudaTransform, x: &DevVector, out: &mut DevVector) -> Result<()> {
        let Some(l) = &self.l else {
            return Ok(());
        };
        let tl = toeplitz::launch(self.ordinal, l.stream())?;
        let (hw, p) = (t.geo.image_len(), t.planes);
        for b in 0..t.of.len() {
            let at = (8 * b * p * hw) as u64;
            toeplitz::apply(
                &tl,
                self.ordinal,
                t.geo.image,
                p,
                (x.ptr + at, out.ptr + at),
                t.grid,
                t.khat + (32 * t.kernel[b] * hw) as u64,
                self.library_work(),
            )?;
        }
        Ok(())
    }

    fn segments(&self, spec: &Spec<Self>, by: &Segmented, keys: Keys) -> Result<CudaSegments> {
        self.pair_kernels(spec, by, keys)
    }

    fn segmented(&self, t: &mut CudaSegments, x: &DevVector, out: &mut DevVector) -> Result<()> {
        self.by_pairs(t, x, out)
    }

    fn density(&self, spec: &Spec<Self>, iterations: usize) -> Result<DevWeights> {
        let (geo, m) = (spec.geo, spec.m);
        let count = spec.traj_lead.items * spec.traj_lead.frames;
        let layout = ops::Layout::new(&geo, m)?;
        let plan = self.take(layout.bytes)?;
        let scratch = self.take(dcf::scratch_bytes(&geo, m, 1))?;
        let out = self.weights_of(count * m)?;
        if let Some(l) = &self.l {
            for t in 0..count {
                let job = dcf::Job {
                    traj: spec.traj.ptr + (8 * m * t) as u64,
                    m,
                    lens: &[m],
                    iterations,
                    normalise: false,
                    plan,
                    scratch,
                    out: out.ptr + (4 * m * t) as u64,
                };
                dcf::prefix_dcf(self.ordinal, l.stream(), &geo, &job)?;
            }
        }
        let n = out.len;
        let mut a = [Arg::P(out.ptr), Arg::P(out.ptr), Arg::L(n as u64)];
        self.run_in(&NONCART, "nc_sqrt", (n, 1), &mut a)?;
        Ok(out)
    }

    fn load(&self, values: &[C32], x: &mut DevVector) -> Result<()> {
        same("load", values.len(), x.len)?;
        match &self.l {
            Some(l) => {
                let flat: Vec<f32> = values.iter().flat_map(|v| [v.re, v.im]).collect();
                l.upload(x.ptr, &flat)
            }
            None => Ok(()),
        }
    }
}

/// Every `Module` of this file, for the compile gate.
#[cfg(test)]
pub(super) const MODULES: &[&super::Module] = &[&NONCART];

/// How close each method of the lane is to the host, with the test that holds it there.
#[cfg(test)]
pub(super) const PRECISION: &[super::Row] = &[
    (
        "solver:cg_sense_b0",
        RelPeak(5e-5),
        "test_solvers_noncart.py",
    ),
    (
        "solver:cg_sense_nufft",
        RelPeak(5e-5),
        "test_solvers_noncart.py",
    ),
    ("solver:gridding", RelPeak(5e-5), "test_solvers_noncart.py"),
    (
        "solver:l1_image_nufft",
        RelPeak(5e-5),
        "test_solvers_noncart.py",
    ),
    (
        "solver:l1_wavelet_nufft",
        RelPeak(5e-5),
        "test_solvers_noncart.py",
    ),
];
