//! The 3-D realisation of `cs_recon_artifacts` (`catalogue/recon_cs.py`, `cs_recon_volume`): the
//! volume, edge-padded to a multiple of `2^L`, undersampled on one variable-density `(kz, ky)`
//! mask per call ([`cartesian_plane`], draw `lines`) and reconstructed by `iterations` ISTA steps with
//! the 3-D Haar soft threshold at `λ` per sample. Every `(sample, coil)` volume is its own image.
//! The mask keeps whole readout lines, so a finite volume transforms over `(kz, ky)` only; one
//! holding a NaN or infinity takes the full 3-D transform, as the owner's `fftnc`.

use super::super::super::core::error::Result;
use super::super::super::core::scoped_par;
use super::super::super::kernels::alloc;
use super::super::super::kernels::fft::{Conv, Dir, UnitPlan};
use super::super::super::kernels::haar;
use super::super::super::kernels::math::elementwise::{magnitude_threads, mul_real};
use super::super::super::kernels::math::pad::{PadMode, source_index};
use super::super::C32;
use super::super::cs::{CsRecon, cs_checks, shrink};
use super::super::noise::signal_levels;
use super::ksample::cartesian_plane;
use super::plan::VolPlan;
use super::{Vol, VolRun};

/// The ISTA count and Haar levels, the padded `(D, H, W)`, the `(kz, ky)` mask `[D, H]` (0/1) and
/// the threshold scale (`λ = scale p99(|x|)` per sample).
pub(crate) struct Cs3Plan {
    pub iterations: usize,
    pub levels: usize,
    pub dims: [usize; 3],
    pub mask: Vec<f32>,
    pub scale: f64,
}

impl VolRun for CsRecon {
    fn plan(&self, v: &Vol) -> Result<Option<VolPlan>> {
        let Some((iterations, levels)) = cs_checks(self, v.theta)? else {
            return Ok(None);
        };
        let [_, _, d, h, w] = v.shape;
        let dims = [d, h, w].map(|n| n.div_ceil(1 << levels) << levels);
        let axis = "cs_recon_artifacts";
        // Each volume runs on two padded complex copies.
        alloc::reserve(
            alloc::elems(&dims, axis, "wavelet_levels")?,
            16,
            axis,
            "wavelet_levels",
        )?;
        let r = 1.0 + (self.r_max - 1.0) * v.theta;
        let mask = cartesian_plane(
            v,
            (1, dims[0], dims[1]),
            r,
            self.center_fraction,
            Some(self.alpha.0),
        )?;
        Ok(Some(VolPlan::Cs(Cs3Plan {
            iterations,
            levels,
            dims,
            mask,
            scale: (v.theta / self.lambda_ramp).min(1.0) * self.lambda_max,
        })))
    }
}

/// The edge-padded `dims` copy of a `[d, h, w]` volume.
fn padded(src: &[C32], [d, h, w]: [usize; 3], dims: [usize; 3]) -> Vec<C32> {
    let index = |n: usize, m: usize| -> Vec<usize> {
        (0..m)
            .map(|i| source_index(i as isize, n, PadMode::Edge) as usize)
            .collect()
    };
    let (zs, ys, xs) = (index(d, dims[0]), index(h, dims[1]), index(w, dims[2]));
    let mut out = Vec::with_capacity(dims.iter().product());
    for &z in &zs {
        for &y in &ys {
            let row = &src[(z * h + y) * w..][..w];
            out.extend(xs.iter().map(|&x| row[x]));
        }
    }
    out
}

pub(crate) fn run_host(p: &Cs3Plan, v: &Vol, x: &[C32], out: &mut [C32]) -> Result<()> {
    let [_, c, d, h, w] = v.shape;
    let n = d * h * w;
    let [_, hp, wp] = p.dims;
    let mut mags = vec![0f32; x.len()];
    magnitude_threads(x, &mut mags, v.threads)?;
    let lam: Vec<f32> = signal_levels(v.ctx, &mags)?
        .iter()
        .map(|&l| p.scale as f32 * l)
        .collect();
    drop(mags);
    let plans = |axes: &[usize]| {
        (
            UnitPlan::<f32>::new(&p.dims, axes, Dir::Forward, Conv::Centred),
            UnitPlan::<f32>::new(&p.dims, axes, Dir::Inverse, Conv::Centred),
        )
    };
    let (hybrid, full) = (plans(&[0, 1]), plans(&[0, 1, 2]));
    let coarse = p.dims.map(|m| m >> p.levels);
    let t = scoped_par::threads_for(size_of_val(x) * 4, v.threads);
    scoped_par::try_for_each_run(out, n, t, |first, run| -> Result<()> {
        let (mut sf, mut si) = (hybrid.0.scratch(), hybrid.1.scratch());
        let (mut ff, mut fi) = (full.0.scratch(), full.1.scratch());
        for (k, vol) in run.chunks_exact_mut(n).enumerate() {
            let src = &x[(first + k) * n..][..n];
            let thr = lam[(first + k) / c];
            let finite = src.iter().all(|z| z.re.is_finite() && z.im.is_finite());
            let ((fwd, inv), sf, si) = if finite {
                (&hybrid, &mut sf, &mut si)
            } else {
                (&full, &mut ff, &mut fi)
            };
            let mut y = padded(src, [d, h, w], p.dims);
            fwd.run(None, &mut y, sf);
            // torch's `k * mask`: the complex multiply by `(m, 0)`, kept lines included.
            for (row, &m) in y.chunks_exact_mut(wp).zip(&p.mask) {
                row.iter_mut().for_each(|z| *z = mul_real(*z, m));
            }
            let mut im = y.clone();
            inv.run(None, &mut im, si);
            for _ in 0..p.iterations {
                fwd.run(None, &mut im, sf);
                let lines = im.chunks_exact_mut(wp).zip(y.chunks_exact(wp));
                for ((row, kept), &m) in lines.zip(&p.mask) {
                    if m != 0.0 {
                        row.copy_from_slice(kept);
                    }
                }
                inv.run(None, &mut im, si);
                haar::volume(&mut im, p.dims, p.levels, false);
                for (i, z) in im.iter_mut().enumerate() {
                    let (a, b, c) = (i / (hp * wp), i / wp % hp, i % wp);
                    if a >= coarse[0] || b >= coarse[1] || c >= coarse[2] {
                        *z = shrink(*z, thr);
                    }
                }
                haar::volume(&mut im, p.dims, p.levels, true);
            }
            for (row, dst) in vol.chunks_exact_mut(w).enumerate() {
                let (z, y) = (row / h, row % h);
                dst.copy_from_slice(&im[(z * hp + y) * wp..][..w]);
            }
        }
        Ok(())
    })
}
