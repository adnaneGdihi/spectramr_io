//! [`Ops`] of [`super::grappa_gfactor`] on host slices, a pixel at a time over
//! [`combined`](super::noise_cpu::combined); `gmap.cu` holds the same arithmetic.

use super::grappa_gfactor::{Gmap, Ops};
use super::noise_cpu::{combined, from_centre, roots};
use crate::core::error::{Error, Result};
use crate::core::scoped_par::{threads_for, try_for_each_run};
use crate::kernels::linalg::C64;
use crate::solvers::space::{C32, Space};
use crate::solvers::space_cpu::{CpuSpace, CpuVector, same};
use std::ops::Range;

/// `v Psi v^H`.
fn form(v: &[C64], psi: &[C32]) -> f64 {
    let coils = v.len();
    let mut total = 0.0;
    for a in 0..coils {
        let mut row = C64::new(0.0, 0.0);
        for b in 0..coils {
            let q = psi[a * coils + b];
            row += C64::new(q.re.into(), q.im.into()) * v[b].conj();
        }
        total += (v[a] * row).re;
    }
    total
}

impl Ops for CpuSpace<'_> {
    fn covariance(&self, v: &CpuVector) -> Result<Option<Vec<C64>>> {
        let wide = |z: &C32| C64::new(z.re.into(), z.im.into());
        Ok(Some(v.get().iter().map(wide).collect()))
    }

    fn psi(&self, given: Option<&CpuVector>, coils: usize, out: &mut CpuVector) -> Result<()> {
        let n = coils * coils;
        let out = out.get_mut()?;
        same("covariance copies", out.len(), self.items() * n)?;
        for o in out.chunks_exact_mut(n) {
            match given {
                Some(v) => o.copy_from_slice(v.get()),
                None => {
                    o.fill(C32::default());
                    o.iter_mut().step_by(coils + 1).for_each(|o| o.re = 1.0);
                }
            }
        }
        Ok(())
    }

    fn gmap(
        &self,
        job: &Gmap<Vec<u32>>,
        items: Range<usize>,
        weights: &CpuVector,
        sens: &CpuVector,
        psi: &CpuVector,
        out: &mut CpuVector,
    ) -> Result<()> {
        let (coils, (h, w)) = (job.coils, job.plane);
        let hw = h * w;
        let (weights, sens, psi) = (weights.get(), sens.get(), psi.get());
        same("sensitivities", sens.len(), job.lead * coils * hw)?;
        let per = weights.len() / self.items();
        let (eh, ew) = (roots(h), roots(w));
        let out = out.get_mut()?;
        same("g-factor", out.len(), self.items() * hw)?;
        let out = &mut out[items.start * hw..items.end * hw];
        let work = 64 * coils * job.sys.sources.len() * out.len();
        try_for_each_run(out, w, threads_for(work, self.threads()), |first, run| {
            let (mut p, mut sums, mut v) = (Vec::new(), Vec::new(), Vec::new());
            for (k, o) in run.iter_mut().enumerate() {
                let at = first * w + k;
                let (item, at) = (items.start + at / hw, at % hw);
                let own = &sens[(item % job.lead) * coils * hw..][..coils * hw];
                p.clear();
                p.extend((0..coils).map(|c| {
                    let z = own[c * hw + at];
                    C64::new(z.re.into(), -f64::from(z.im))
                }));
                let m = (from_centre(at / w, h), from_centre(at % w, w));
                let own = &weights[item * per..][..per];
                combined(
                    job.sys,
                    own,
                    job.window,
                    (&eh, &ew),
                    m,
                    &p,
                    &mut sums,
                    &mut v,
                );
                let psi = &psi[item * coils * coils..][..coils * coils];
                let (got, full) = (form(&v, psi), form(&p, psi));
                // No sensitivity: outside the object, 0 as in `sense_unfold`.
                let g = if full <= 0.0 {
                    0.0
                } else if got >= 0.0 {
                    (got / full).sqrt() * job.fraction
                } else {
                    f64::NAN
                };
                *o = C32::new(g as f32, 0.0);
            }
            Ok::<_, Error>(())
        })
    }
}
