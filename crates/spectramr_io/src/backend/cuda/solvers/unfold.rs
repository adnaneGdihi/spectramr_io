//! The device half of `solvers/kspace/sense_unfold` over `unfold.cu`.

use super::{Arg, CudaSpace, DevVector, Module};
use crate::core::error::Result;
use crate::solvers::kspace::sense_unfold::{Lattice, Ops};
use std::ops::Range;

pub(crate) static MODULE: Module = Module {
    name: "solvers_unfold.cu",
    source: concat!(
        include_str!("../runtime/fconst.cuh"),
        include_str!("../runtime/sense_normal.cuh"),
        include_str!("common.cuh"),
        "#define SN_MAXC 32\n#define SN_MAXR 8\n",
        include_str!("unfold.cu")
    ),
    kernels: &["su_unfold"],
};

impl Ops for CudaSpace {
    fn unfold(
        &self,
        l: &Lattice,
        items: Range<usize>,
        (maps, map_items): (&DevVector, usize),
        aliased: &DevVector,
        image: &mut DevVector,
        g: &mut DevVector,
    ) -> Result<()> {
        let (h, w) = l.plane;
        let hw = h * w;
        let (n, width, stride, across) = if l.rows { (h, w, w, 1) } else { (w, h, 1, w) };
        super::same("image", image.len, g.len)?;
        super::same("aliased", aliased.len, image.len * l.coils)?;
        super::same("maps", maps.len, map_items * l.coils * hw)?;
        let sets = n / l.r * width;
        let total = sets * items.len();
        let int = |v: usize| Arg::U(v as u32);
        let long = |v: usize| Arg::L(v as u64);
        let mut a = [
            Arg::P(maps.ptr),
            Arg::P(aliased.ptr),
            Arg::P(image.ptr),
            Arg::P(g.ptr),
            int(l.coils),
            int(l.r),
            int(l.q),
            int(n),
            long(stride),
            long(across),
            long(hw),
            int(map_items),
            int(items.start),
            long(sets),
            long(total),
        ];
        self.run_in(&MODULE, "su_unfold", (total, 1), &mut a)
    }
}

#[cfg(test)]
mod tests {
    use crate::solvers::kspace::sense_unfold::{MAX_COILS, MAX_R};

    #[test]
    fn the_device_arrays_hold_what_the_row_admits() {
        let degrade = include_str!("../degrade/sense.cu");
        for source in [super::MODULE.source, degrade] {
            assert!(source.contains(&format!("#define SN_MAXC {MAX_COILS}\n")));
            assert!(source.contains(&format!("#define SN_MAXR {MAX_R}\n")));
        }
    }
}
