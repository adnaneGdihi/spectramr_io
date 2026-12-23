//! `S x` and `S^H y` of the CPU space, a row of pixels at a time.

use super::super::cpu_loops as lp;
use super::super::space::{C32, Coils};
use super::{CpuSpace, CpuVector, same};
use crate::core::error::Result;
use crate::core::scoped_par::{threads_for, try_for_each_run};

pub(super) fn maps_fit(c: &Coils, maps: &CpuVector) -> Result<()> {
    same("coil maps", maps.get().len(), c.maps_len())
}

impl CpuSpace<'_> {
    pub(super) fn expanded(
        &self,
        c: &Coils,
        maps: &CpuVector,
        x: &CpuVector,
        y: &mut CpuVector,
    ) -> Result<()> {
        maps_fit(c, maps)?;
        same("image", x.get().len(), self.items * c.image())?;
        let (n, w, maps, x) = (c.grid.plane(), c.grid.w, maps.get(), x.get());
        self.coil_planes(c, y.get_mut()?, |(i, f, coil), p| {
            let (lead, frame) = (c.maps.at(i, f), i * c.grid.frames + f);
            for (r, row) in p.chunks_mut(w).enumerate() {
                for m in 0..c.sets {
                    let s = n * ((lead * c.sets + m) * c.coils + coil) + r * w;
                    let q = n * (frame * c.sets + m) + r * w;
                    let (s, x) = (&maps[s..s + w], &x[q..q + w]);
                    if m == 0 {
                        lp::times(s, x, row);
                    } else {
                        lp::add_times(s, x, row);
                    }
                }
            }
        })
    }

    pub(super) fn combined(
        &self,
        c: &Coils,
        maps: &CpuVector,
        y: &CpuVector,
        x: &mut CpuVector,
    ) -> Result<()> {
        maps_fit(c, maps)?;
        same("coil data", y.get().len(), self.items * c.data())?;
        same("image", x.get().len(), self.items * c.image())?;
        let (n, w, maps, y) = (c.grid.plane(), c.grid.w, maps.get(), y.get());
        let t = threads_for(2 * std::mem::size_of_val(y), self.threads);
        try_for_each_run(x.get_mut()?, w, t, |first, run| {
            for (k, row) in run.chunks_mut(w).enumerate() {
                let (q, r) = ((first + k) / c.grid.h, (first + k) % c.grid.h);
                let (q, m) = (q / c.sets, q % c.sets);
                let lead = c.maps.at(q / c.grid.frames, q % c.grid.frames);
                row.fill(C32::default());
                for coil in 0..c.coils {
                    let s = ((lead * c.sets + m) * c.coils + coil) * n + r * w;
                    let q = (q * c.coils + coil) * n + r * w;
                    lp::add_conj(&maps[s..s + w], &y[q..q + w], row);
                }
            }
            Ok(())
        })
    }
}
